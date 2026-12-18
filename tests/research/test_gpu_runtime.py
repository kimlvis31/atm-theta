"""Offline NVRTC compilation, CUDA argument ABI, stream, and cache coverage."""
import builtins
import ctypes
import runpy
import unittest
from unittest import mock

from research.core.simulation.gpu import precision, runtime


SOURCE = '''
extern "C" __global__ void transform(const REAL *input, REAL *output,
                                    REAL scale, REAL bias, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = input[i] * scale + bias + sqrt(fabs(input[i]));
}
'''


class RuntimeImportTests(unittest.TestCase):
    def testImportDoesNotImportTorchOrInitializeCuda(self):
        original = builtins.__import__

        def importModule(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('CPU runtime import must not import torch')
            return original(name, *args, **kwargs)

        with mock.patch('builtins.__import__', side_effect = importModule):
            namespace = runpy.run_path(runtime.__file__)
        self.assertIsNone(namespace['_runtime'])

    def testInvalidSourceAndNameFailBeforeCudaAccess(self):
        for source, name in (('', 'kernel'), (None, 'kernel'), ('\0', 'kernel'),
                             ('source', ''), ('source', 'invalid-name'), ('source', None)):
            with self.subTest(source = source, name = name):
                with self.assertRaises(ValueError):
                    runtime.compile_kernel(source, name)

    def testPrecisionHasOneValidatedGlobalSetting(self):
        for value in (32, 64):
            self.assertEqual(precision.validate_precision(value), value)
            with mock.patch.object(precision, 'DATATYPE_PRECISION', value):
                self.assertEqual(precision.get_precision(), value)
        for value in (16, 8, 128, True, 32.0, '32', None):
            with self.subTest(value = value):
                with self.assertRaisesRegex(ValueError, 'unsupported'):
                    precision.validate_precision(value)
                with mock.patch.object(precision, 'DATATYPE_PRECISION', value):
                    with self.assertRaises(ValueError):
                        precision.get_precision()


class CudaRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA hardware is unavailable')
        cls.torch = torch
        cls.device = torch.cuda.current_device()
        cls.source = SOURCE.replace('REAL', 'float')
        cls.kernel = runtime.compile_kernel(cls.source, 'transform', device = cls.device)

    def arguments(self):
        torch = self.torch
        inputs = torch.linspace(-2, 4, 513, dtype = torch.float32, device = self.device)
        outputs = torch.empty_like(inputs)
        return inputs, outputs, ctypes.c_float(1.25), ctypes.c_float(-0.125), ctypes.c_int(inputs.numel())

    def testRealCompilationAndCurrentStreamMatchCpu(self):
        torch = self.torch
        for real, dtype, scalar, tolerance in (('float', torch.float32, ctypes.c_float, 1e-6),
                                               ('double', torch.float64, ctypes.c_double, 1e-12)):
            with self.subTest(real = real):
                source = SOURCE.replace('REAL', real)
                kernel = runtime.compile_kernel(source, 'transform', device = f'cuda:{self.device}')
                cpu = torch.linspace(-2, 4, 513, dtype = dtype)
                expected = cpu * 1.25 - 0.125 + cpu.abs().sqrt()
                stream = torch.cuda.Stream(device = self.device)
                with torch.cuda.stream(stream):
                    inputs = cpu.to(device = f'cuda:{self.device}')
                    outputs = torch.empty_like(inputs)
                    kernel(grid = 3, block = 256,
                           args = (inputs, outputs, scalar(1.25), scalar(-0.125), ctypes.c_int(cpu.numel())))
                    # A torch operation after the driver launch must see its result on the same stream.
                    result = outputs + 1
                stream.synchronize()
                torch.testing.assert_close(result.cpu(), expected + 1, rtol = tolerance, atol = tolerance)

    def testCacheReusesCompilationAcrossDeviceForms(self):
        source = self.source + '\n// runtime cache test\n'
        key = (self.device, source, 'transform')
        # A previous invocation in this process may have populated the process cache.
        alreadyCached = key in runtime._runtime.kernels
        function = runtime._runtime.nvrtc.nvrtcCompileProgram
        with mock.patch.object(runtime._runtime.nvrtc, 'nvrtcCompileProgram', wraps = function) as compileProgram:
            first = runtime.compile_kernel(source, 'transform', device = self.device)
            second = runtime.compile_kernel(source, 'transform', device = self.torch.device(f'cuda:{self.device}'))
            self.assertIs(first, second)
            self.assertEqual(compileProgram.call_count, 0 if alreadyCached else 1)
        self.assertIsNot(first, self.kernel)

    def testCompilationDiagnosticsAndMissingExternName(self):
        with self.assertRaisesRegex(RuntimeError, 'NVRTC compilation failed.*broken'):
            runtime.compile_kernel('extern "C" __global__ void broken() { invalid syntax; }',
                                   'broken', device = self.device)
        with self.assertRaisesRegex(ValueError, 'extern "C"'):
            runtime.compile_kernel(self.source, 'missing', device = self.device)
        self.assertNotIn((self.device, self.source, 'missing'), runtime._runtime.kernels)

    def testRejectsLaunchDimensionsAndUnsafeArgumentAbi(self):
        args = self.arguments()
        for grid, block in ((0, 128), (-1, 128), (1.5, 128), (True, 128), (1, 0),
                             (1, -1), (1, self.kernel.maxBlock + 1), (2147483648, 128)):
            with self.subTest(grid = grid, block = block):
                with self.assertRaises(ValueError):
                    self.kernel(grid, block, args)
        with self.assertRaises(TypeError):
            self.kernel(3, 256, list(args))
        for bad in (args[:-1], args + (ctypes.c_int(1),)):
            with self.assertRaisesRegex(ValueError, 'requires 5 arguments'):
                self.kernel(3, 256, bad)
        with self.assertRaisesRegex(TypeError, 'ctypes numeric scalar'):
            self.kernel(3, 256, (*args[:-1], 513))
        with self.assertRaisesRegex(ValueError, 'requires 4 bytes'):
            self.kernel(3, 256, (*args[:-1], ctypes.c_longlong(513)))
        with self.assertRaisesRegex(TypeError, 'ctypes numeric scalar'):
            self.kernel(3, 256, (ctypes.c_void_p(args[0].data_ptr()), *args[1:]))
        with self.assertRaisesRegex(ValueError, 'must be on cuda'):
            self.kernel(3, 256, (args[0].cpu(), *args[1:]))
        with self.assertRaisesRegex(ValueError, 'must be contiguous'):
            self.kernel(3, 256, (args[0][::2], *args[1:]))

    def testDriverErrorIsReportedAndPreviousContextIsRestored(self):
        args = self.arguments()
        getContext = runtime._bind(runtime._runtime.driver, 'cuCtxGetCurrent',
                                   [ctypes.POINTER(ctypes.c_void_p)])
        before, after = ctypes.c_void_p(), ctypes.c_void_p()
        runtime._runtime.checkDriver(getContext(ctypes.byref(before)), 'cuCtxGetCurrent')
        with mock.patch.object(runtime._runtime.driver, 'cuLaunchKernel', return_value = 1):
            with self.assertRaisesRegex(RuntimeError, 'cuLaunchKernel.*CUDA_ERROR_INVALID_VALUE'):
                self.kernel(3, 256, args)
        runtime._runtime.checkDriver(getContext(ctypes.byref(after)), 'cuCtxGetCurrent')
        self.assertEqual(before.value, after.value)
        # The same module remains usable after a rejected launch.
        args = self.arguments()
        self.kernel(3, 256, args)
        self.torch.cuda.current_stream(self.device).synchronize()
        expected = args[0].cpu() * 1.25 - 0.125 + args[0].cpu().abs().sqrt()
        self.torch.testing.assert_close(args[1].cpu(), expected)

    def testCpuDeviceAndInvalidDeviceAreRejected(self):
        for device in ('cpu', -1, self.torch.cuda.device_count(), True):
            with self.subTest(device = device):
                with self.assertRaises(ValueError):
                    runtime.compile_kernel(self.source, 'transform', device = device)
