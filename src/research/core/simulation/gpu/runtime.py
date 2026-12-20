"""Compile small CUDA C++ kernels using the NVRTC shipped with PyTorch.

Importing this module does not import torch or initialize CUDA. Compilation and
launching use PyTorch's primary context and current stream. Compiled modules and
their retained primary contexts live until process exit; unloading a module
while an asynchronous launch is running would be unsafe.

Kernel arguments must be contiguous CUDA tensors or explicit ctypes numeric
scalars matching the C++ parameter types. Launches are asynchronous, like torch
operations: execution errors surface at the caller's next stream synchronization.
"""
from contextlib import contextmanager
import ctypes
from ctypes.util import find_library
import os
from pathlib import Path
import re
import threading


_runtime = None
_runtimeLock = threading.Lock()
_scalarTypes = (ctypes.c_bool, ctypes.c_byte, ctypes.c_ubyte, ctypes.c_char,
                ctypes.c_short, ctypes.c_ushort, ctypes.c_int, ctypes.c_uint,
                ctypes.c_long, ctypes.c_ulong, ctypes.c_longlong,
                ctypes.c_ulonglong, ctypes.c_float, ctypes.c_double)


def _bind(library, name, arguments, result = ctypes.c_int):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


def _loadNvrtc(torch):
    torchDir = Path(torch.__file__).resolve().parent
    directories = [torchDir / 'lib', torchDir.parent / 'nvidia' / 'cuda_nvrtc' / 'lib']
    for variable in ('CUDA_PATH', 'CUDA_HOME'):
        if os.environ.get(variable):
            cudaDir = Path(os.environ[variable])
            directories.extend((cudaDir / 'bin', cudaDir / 'lib64'))
    if os.name != 'nt':
        directories.append(torchDir.parent / 'nvidia' / 'cu13' / 'lib')
    pattern = 'nvrtc64_*.dll' if os.name == 'nt' else 'libnvrtc.so*'
    def libraryOrder(path):
        standard = os.name != 'nt' or re.fullmatch(r'nvrtc64_\d+_\d+\.dll', path.name) is not None
        return (not standard, path.name)
    candidates = [str(path) for directory in directories for path in sorted(directory.glob(pattern), key = libraryOrder)
                  if 'builtins' not in path.name]
    located = find_library('nvrtc')
    if located:
        candidates.append(located)
    candidates.extend(('nvrtc64_120_0.dll',) if os.name == 'nt' else
                      ('libnvrtc.so', 'libnvrtc.so.12', 'libnvrtc.so.11.2', 'libnvrtc.so.13'))
    errors = []
    dllDirectories = []
    for candidate in dict.fromkeys(candidates):
        try:
            if os.name == 'nt' and Path(candidate).is_absolute():
                # NVRTC also loads its companion nvrtc-builtins DLL at compile time.
                dllDirectories.append(os.add_dll_directory(str(Path(candidate).parent)))
            return ctypes.CDLL(candidate), dllDirectories
        except OSError as error:
            errors.append(f'{candidate}: {error}')
    for directory in dllDirectories:
        directory.close()
    raise RuntimeError('Cannot load CUDA NVRTC from the PyTorch/CUDA installation. ' + '; '.join(errors))


def _parameterSizes(ptx, name):
    # PTX is the compiler's ABI description; validating it prevents the driver
    # from reading beyond a short kernelParams array or a too-small scalar.
    entries = _entryParameters(ptx)
    if name not in entries:
        raise ValueError(f'CUDA kernel {name!r} was not found; declare it extern "C" __global__.')
    return _parseParameterSizes(entries[name])


def _entryParameters(ptx):
    """Retain entry declarations, without validating unused entry ABIs."""
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', ptx.decode('utf-8'), flags = re.S)
    return dict(re.findall(r'\.entry\s+([A-Za-z_][A-Za-z_0-9]*)\s*\((.*?)\)', text, re.S))


def _parseParameterSizes(parameters):
    sizes = []
    for parameter in parameters.split(','):
        if not parameter.strip():
            continue
        match = re.fullmatch(r'\s*\.param\s+(?:\.align\s+\d+\s+)?'
                             r'\.(?P<kind>[busf])(?P<bits>8|16|32|64)\s+'
                             r'(?:(?P<pointer>\.ptr)(?:\s*\.(?:const|global|local|shared))?'
                             r'(?:\s*\.align\s+(?P<alignment>\d+))?\s+)?'
                             r'\w+\s*(?:\[\s*(?P<count>\d+)\s*\])?\s*', parameter)
        invalid = match is None
        if match is not None and match.group('pointer'):
            alignment = int(match.group('alignment') or 4)
            invalid = (match.group('kind') not in ('u','b') or match.group('bits') not in ('32','64') or
                       alignment < 1 or alignment & (alignment - 1) != 0)
        if invalid:
            raise RuntimeError(f'Unsupported CUDA kernel parameter ABI: {parameter.strip()}')
        # .ptr .align describes the pointee, never the argument's ABI width.
        sizes.append(int(match.group('bits')) // 8 * int(match.group('count') or 1))
    return tuple(sizes)


class _Runtime:
    def __init__(self, torch):
        self.pid = os.getpid()
        self.torch = torch
        self.lock = threading.RLock()
        self.contexts = {}
        self.kernels = {}
        self.modules = {}
        self._options_by_device = {}
        self._supported_arches = None
        self.nvrtc_version = None
        try:
            loader = ctypes.WinDLL if os.name == 'nt' else ctypes.CDLL
            self.driver = loader('nvcuda.dll' if os.name == 'nt' else 'libcuda.so.1')
            self.nvrtc, self.dllDirectories = _loadNvrtc(torch)
        except OSError as error:
            raise RuntimeError(f'Cannot load the NVIDIA CUDA driver: {error}') from error
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        _bind(self.driver, 'cuInit', [ctypes.c_uint])
        _bind(self.driver, 'cuGetErrorName', [integer, ctypes.POINTER(ctypes.c_char_p)])
        _bind(self.driver, 'cuGetErrorString', [integer, ctypes.POINTER(ctypes.c_char_p)])
        _bind(self.driver, 'cuDeviceGet', [ctypes.POINTER(integer), integer])
        _bind(self.driver, 'cuDevicePrimaryCtxRetain', [ctypes.POINTER(pointer), integer])
        _bind(self.driver, 'cuCtxPushCurrent_v2', [pointer])
        _bind(self.driver, 'cuCtxPopCurrent_v2', [ctypes.POINTER(pointer)])
        _bind(self.driver, 'cuModuleLoadData', [ctypes.POINTER(pointer), pointer])
        _bind(self.driver, 'cuModuleUnload', [pointer])
        _bind(self.driver, 'cuModuleGetFunction', [ctypes.POINTER(pointer), pointer, ctypes.c_char_p])
        _bind(self.driver, 'cuFuncGetAttribute', [ctypes.POINTER(integer), integer, pointer])
        _bind(self.driver, 'cuLaunchKernel', [pointer, *([ctypes.c_uint] * 7), pointer,
                                            ctypes.POINTER(pointer), ctypes.POINTER(pointer)])
        _bind(self.nvrtc, 'nvrtcGetErrorString', [integer], ctypes.c_char_p)
        _bind(self.nvrtc, 'nvrtcCreateProgram', [ctypes.POINTER(pointer), ctypes.c_char_p,
                                               ctypes.c_char_p, integer, pointer, pointer])
        _bind(self.nvrtc, 'nvrtcDestroyProgram', [ctypes.POINTER(pointer)])
        _bind(self.nvrtc, 'nvrtcCompileProgram', [pointer, integer, ctypes.POINTER(ctypes.c_char_p)])
        for suffix in ('PTX', 'ProgramLog'):
            _bind(self.nvrtc, f'nvrtcGet{suffix}Size', [pointer, ctypes.POINTER(ctypes.c_size_t)])
            _bind(self.nvrtc, f'nvrtcGet{suffix}', [pointer, pointer])
        _bind(self.nvrtc, 'nvrtcGetNumSupportedArchs', [ctypes.POINTER(integer)])
        _bind(self.nvrtc, 'nvrtcGetSupportedArchs', [ctypes.POINTER(integer)])
        if hasattr(self.nvrtc, 'nvrtcVersion'):
            version = _bind(self.nvrtc, 'nvrtcVersion', [ctypes.POINTER(integer),ctypes.POINTER(integer)])
            major,minor = integer(),integer()
            if version(ctypes.byref(major),ctypes.byref(minor)) == 0:
                self.nvrtc_version = (major.value,minor.value)
        self.checkDriver(self.driver.cuInit(0), 'cuInit')

    def checkDriver(self, result, operation):
        if result:
            name, description = ctypes.c_char_p(), ctypes.c_char_p()
            self.driver.cuGetErrorName(result, ctypes.byref(name))
            self.driver.cuGetErrorString(result, ctypes.byref(description))
            detail = (description.value or b'Unknown CUDA driver error').decode('utf-8', errors = 'replace')
            label = (name.value or b'CUDA_ERROR').decode('ascii', errors = 'replace')
            raise RuntimeError(f'{operation} failed: {label} ({result}): {detail}')

    def checkNvrtc(self, result, operation):
        if result:
            detail = self.nvrtc.nvrtcGetErrorString(result).decode('utf-8', errors = 'replace')
            raise RuntimeError(f'{operation} failed: {detail} ({result})')

    @contextmanager
    def context(self, index):
        # Push/pop preserves any context previously current on this thread.
        with self.torch.cuda.device(index):
            with self.lock:
                if index not in self.contexts:
                    device, context = ctypes.c_int(), ctypes.c_void_p()
                    self.checkDriver(self.driver.cuDeviceGet(ctypes.byref(device), index), 'cuDeviceGet')
                    self.checkDriver(self.driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), device),
                                     'cuDevicePrimaryCtxRetain')
                    self.contexts[index] = context
                context = self.contexts[index]
            self.checkDriver(self.driver.cuCtxPushCurrent_v2(context), 'cuCtxPushCurrent')
            try:
                yield
            finally:
                popped = ctypes.c_void_p()
                self.checkDriver(self.driver.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
                if popped.value != context.value:
                    raise RuntimeError('CUDA context changed during the kernel operation.')

    def _compiler_options(self, index):
        if index not in self._options_by_device:
            major,minor = self.torch.cuda.get_device_capability(index)
            if self._supported_arches is None:
                count = ctypes.c_int()
                self.checkNvrtc(self.nvrtc.nvrtcGetNumSupportedArchs(ctypes.byref(count)), 'nvrtcGetNumSupportedArchs')
                supported = (ctypes.c_int * count.value)()
                self.checkNvrtc(self.nvrtc.nvrtcGetSupportedArchs(supported), 'nvrtcGetSupportedArchs')
                self._supported_arches = tuple(supported)
            compatible = [arch for arch in self._supported_arches if arch <= major*10+minor]
            if not compatible:
                raise RuntimeError(f'NVRTC does not support CUDA compute capability {major}.{minor}.')
            self._options_by_device[index] = (f'--gpu-architecture=compute_{max(compatible)}'.encode('ascii'),
                b'--std=c++14', b'--fmad=false', b'--prec-div=true', b'--prec-sqrt=true', b'--ftz=false')
        return self._options_by_device[index]

    def _compile_ptx(self, source, name, option_values):
        # Each worker owns its program, buffers and errors. Options/source are
        # immutable and identical to the ordinary serial compilation path.
        options = (ctypes.c_char_p * len(option_values))(*option_values)
        program = ctypes.c_void_p()
        self.checkNvrtc(self.nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode('utf-8'),
            b'research_kernel.cu',0,None,None), 'nvrtcCreateProgram')
        try:
            result = self.nvrtc.nvrtcCompileProgram(program,len(options),options)
            if result:
                logSize = ctypes.c_size_t()
                self.checkNvrtc(self.nvrtc.nvrtcGetProgramLogSize(program,ctypes.byref(logSize)), 'nvrtcGetProgramLogSize')
                log = ctypes.create_string_buffer(logSize.value)
                self.checkNvrtc(self.nvrtc.nvrtcGetProgramLog(program,log), 'nvrtcGetProgramLog')
                detail = self.nvrtc.nvrtcGetErrorString(result).decode('utf-8',errors='replace')
                raise RuntimeError(f'NVRTC compilation failed for {name!r}: {detail} ({result})\n'+log.value.decode('utf-8',errors='replace'))
            size = ctypes.c_size_t()
            self.checkNvrtc(self.nvrtc.nvrtcGetPTXSize(program,ctypes.byref(size)), 'nvrtcGetPTXSize')
            ptx = ctypes.create_string_buffer(size.value)
            self.checkNvrtc(self.nvrtc.nvrtcGetPTX(program,ptx), 'nvrtcGetPTX')
            return ptx.value
        finally:
            self.checkNvrtc(self.nvrtc.nvrtcDestroyProgram(ctypes.byref(program)), 'nvrtcDestroyProgram')

    def compile_pair(self, requests, index):
        """Only proven cold independent units overlap; no detached workers."""
        from concurrent.futures import ThreadPoolExecutor
        with self.lock:
            if (self.nvrtc_version is None or self.nvrtc_version < (12,3) or
                    len({source for source,_ in requests}) != 2 or
                    any((index,source) in self.modules for source,_ in requests)):
                return tuple(self.compile(source,name,index) for source,name in requests)
            options = self._compiler_options(index)
            # Holding the publication lock prevents another caller compiling
            # these units again. Workers only touch their private NVRTC programs,
            # never the CUDA context, module dictionaries, or this lock.
            with ThreadPoolExecutor(max_workers=2,thread_name_prefix='research-nvrtc') as workers:
                futures = [workers.submit(self._compile_ptx,source,name,options) for source,name in requests]
                compiled = [future.result() for future in futures]
            return tuple(self.compile(source,name,index,_ptx=ptx)
                         for (source,name),ptx in zip(requests,compiled))

    def compile(self, source, name, index, *, _ptx=None):
        with self.lock:
            key = (index, source, name)
            if key in self.kernels:
                return self.kernels[key]
            module_key = (index, source)
            if module_key in self.modules:
                module, entries, signatures = self.modules[module_key]
                if name not in entries:
                    raise ValueError(f'CUDA kernel {name!r} was not found; declare it extern "C" __global__.')
                sizes = signatures.get(name)
                if sizes is None:
                    sizes = _parseParameterSizes(entries[name])
                with self.context(index):
                    function = ctypes.c_void_p()
                    self.checkDriver(self.driver.cuModuleGetFunction(ctypes.byref(function), module,
                                                                    name.encode('ascii')), 'cuModuleGetFunction')
                    kernel = _Kernel(self, index, name, module, function, sizes)
                # A failed lookup never unloads a module owned by other entries.
                signatures[name] = sizes
                self.kernels[key] = kernel
                return kernel
            ptx = ctypes.create_string_buffer(self._compile_ptx(source,name,self._compiler_options(index)) if _ptx is None else _ptx)
            entries = _entryParameters(ptx.value)
            if name not in entries:
                raise ValueError(f'CUDA kernel {name!r} was not found; declare it extern "C" __global__.')
            sizes = _parseParameterSizes(entries[name])
            with self.context(index):
                module, function = ctypes.c_void_p(), ctypes.c_void_p()
                self.checkDriver(self.driver.cuModuleLoadData(ctypes.byref(module), ptx), 'cuModuleLoadData')
                try:
                    self.checkDriver(self.driver.cuModuleGetFunction(ctypes.byref(function), module,
                                                                    name.encode('ascii')), 'cuModuleGetFunction')
                    kernel = _Kernel(self, index, name, module, function, sizes)
                except BaseException:
                    self.checkDriver(self.driver.cuModuleUnload(module), 'cuModuleUnload')
                    raise
            self.modules[module_key] = (module, entries, {name:sizes})
            self.kernels[key] = kernel
            return kernel


class _Kernel:
    def __init__(self, runtime, index, name, module, function, sizes):
        self.runtime = runtime
        self.device = index
        self.name = name
        self.module = module
        self.function = function
        self.parameterSizes = sizes
        maxBlock = ctypes.c_int()
        runtime.checkDriver(runtime.driver.cuFuncGetAttribute(ctypes.byref(maxBlock), 0, function),
                            'cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)')
        self.maxBlock = maxBlock.value

    def __call__(self, grid, block, args):
        if self.runtime.pid != os.getpid():
            raise RuntimeError('A compiled CUDA kernel cannot be used in a forked child process.')
        for label, value, limit in (('grid', grid, 2147483647), ('block', block, self.maxBlock)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
                raise ValueError(f'{label} must be an integer from 1 to {limit}.')
        if not isinstance(args, tuple):
            raise TypeError('CUDA kernel args must be a tuple of CUDA tensors and ctypes numeric scalars.')
        if len(args) != len(self.parameterSizes):
            raise ValueError(f'CUDA kernel {self.name!r} requires {len(self.parameterSizes)} arguments, '
                             f'got {len(args)}.')
        torch = self.runtime.torch
        values, tensors = [], []
        for position, (argument, size) in enumerate(zip(args, self.parameterSizes)):
            if isinstance(argument, torch.Tensor):
                if argument.device.type != 'cuda' or argument.device.index != self.device:
                    raise ValueError(f'CUDA kernel argument {position} must be on cuda:{self.device}.')
                if argument.layout != torch.strided or not argument.is_contiguous():
                    raise ValueError(f'CUDA kernel argument {position} must be contiguous and strided.')
                value = ctypes.c_void_p(argument.data_ptr())
                tensors.append(argument)
            elif isinstance(argument, _scalarTypes):
                value = argument
            else:
                raise TypeError(f'CUDA kernel argument {position} must be a CUDA tensor or ctypes numeric scalar.')
            if ctypes.sizeof(value) != size:
                raise ValueError(f'CUDA kernel argument {position} requires {size} bytes, '
                                 f'got {ctypes.sizeof(value)}; match the C++ parameter type.')
            values.append(value)
        parameters = (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values))
        with self.runtime.context(self.device):
            stream = torch.cuda.current_stream(self.device)
            # The caching allocator must not recycle tensors used on another stream.
            for tensor in tensors:
                tensor.record_stream(stream)
            self.runtime.checkDriver(self.runtime.driver.cuLaunchKernel(
                self.function, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream.cuda_stream), parameters, None),
                f'cuLaunchKernel({self.name})')


def _validate_compile_request(source, name):
    if not isinstance(source, str) or not source.strip() or '\0' in source:
        raise ValueError('CUDA source must be a nonempty string without NUL characters.')
    if not isinstance(name, str) or re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name) is None:
        raise ValueError('CUDA kernel name must be a C identifier.')


def _runtime_device(device):
    import torch
    if isinstance(device, bool):
        raise ValueError('CUDA device must be a device index or a CUDA torch.device/string.')
    if isinstance(device, int):
        index = device
    elif device is None:
        index = torch.cuda.current_device()
    else:
        selected = torch.device(device)
        if selected.type != 'cuda':
            raise ValueError('CUDA kernels require a CUDA device.')
        index = torch.cuda.current_device() if selected.index is None else selected.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f'CUDA device index {index} is unavailable.')
    torch.cuda.init()
    global _runtime
    with _runtimeLock:
        if _runtime is None or _runtime.pid != os.getpid():
            _runtime = _Runtime(torch)
    return _runtime,index


def compile_kernel(source: str, name: str, *, device = None):
    """Return a cached callable ``kernel(grid: int, block: int, args: tuple)``.

    ``device`` accepts a CUDA torch.device, a CUDA device string, an integer
    device index, or None for torch's current CUDA device. Tensor dtypes and
    scalar signedness must match the C++ parameter types supplied by the caller.
    """
    _validate_compile_request(source,name)
    selected,index = _runtime_device(device)
    return selected.compile(source,name,index)


def compile_pair(requests, *, device=None):
    """Prepare two required independent units, with at most two joined workers."""
    if (not isinstance(requests,(tuple,list)) or len(requests)!=2 or
            any(not isinstance(item,(tuple,list)) or len(item)!=2 for item in requests)):
        raise ValueError('Exactly two (CUDA source, kernel name) requests are required')
    for source,name in requests:
        _validate_compile_request(source,name)
    selected,index = _runtime_device(device)
    return selected.compile_pair(tuple(requests),index)


def context_identity(device):
    """Identify the active CUDA context without loading NVRTC or compiling."""
    import torch
    selected = torch.device(device)
    if selected.type != 'cuda':
        raise ValueError('CUDA execution scopes require a CUDA device.')
    index = torch.cuda.current_device() if selected.index is None else selected.index
    torch.cuda.init()
    with torch.cuda.device(index):
        torch.cuda.current_stream(index)
        driver = _runtime.driver if _runtime is not None and _runtime.pid == os.getpid() else (
            (ctypes.WinDLL if os.name == 'nt' else ctypes.CDLL)('nvcuda.dll' if os.name == 'nt' else 'libcuda.so.1'))
        current = ctypes.c_void_p()
        query = _bind(driver,'cuCtxGetCurrent',[ctypes.POINTER(ctypes.c_void_p)])
        status = query(ctypes.byref(current))
        if status == 0 and current.value is None:
            # A new host thread may see existing CUDA tensors before it has
            # issued a runtime operation. Initialize its primary context without
            # allocating tensor storage or synchronizing another job.
            torch.cuda.Event().record(torch.cuda.current_stream(index))
            status = query(ctypes.byref(current))
        if status or current.value is None:
            raise RuntimeError('Cannot identify the current CUDA execution context: '+str(status))
        return index,current.value
