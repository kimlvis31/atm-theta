"""Research-only mixed training; model and optimizer master storage stay FP32."""
import torch

from research.core.cli.training_input import resolve_training_precision


class TrainingPrecision:
    def __init__(self, precision, device):
        self.bits = resolve_training_precision(precision)
        self.device = torch.device(device)
        self.scaler = None
        if self.bits==16:
            try:
                if self.device.type not in ('cpu','cuda'):
                    raise RuntimeError('Only CPU and CUDA AMP backends are supported')
                if not torch.amp.autocast_mode.is_autocast_available(self.device.type):
                    raise RuntimeError('The device has no autocast implementation')
                # No random initialization or original model/optimizer is touched.
                weight = torch.ones((1,1),dtype=torch.float32,device=self.device,requires_grad=True)
                optimizer = torch.optim.SGD([weight],lr=.01)
                probe = torch.amp.GradScaler(self.device.type,init_scale=128.)
                with torch.autocast(device_type=self.device.type,dtype=torch.float16):
                    output = torch.nn.functional.linear(torch.ones_like(weight),weight)
                if output.dtype!=torch.float16 or not probe.is_enabled():
                    raise RuntimeError('FP16 autocast or gradient scaling was disabled')
                probe.scale(output.float().square().mean()).backward()
                probe.step(optimizer)
                probe.update()
                if not torch.isfinite(weight).all().item() or weight.item()>=1:
                    raise RuntimeError('FP16 forward/backward/optimizer capability check failed')
                self.scaler = torch.amp.GradScaler(self.device.type)
            except (AttributeError,RuntimeError,TypeError,ValueError) as error:
                raise RuntimeError('trainingPrecision=16 is unsupported on '+str(self.device)+
                                   ': '+str(error)+'; select FP32 explicitly') from error

    def forward(self, model, inputs):
        if self.bits==32:
            return model(inputs)
        # Keep the last linear/probability head FP32. Merely casting a half
        # sigmoid to float before BCELoss cannot protect its backward gradient.
        with torch.autocast(device_type=self.device.type,dtype=torch.float16):
            if isinstance(model,torch.nn.Sequential):
                layers = tuple(model.children())
                last = max(index for index,layer in enumerate(layers) if isinstance(layer,torch.nn.Linear))
                hidden,used_half = inputs,False
                for layer in layers[:last]:
                    hidden = layer(hidden)
                    used_half = used_half or hidden.dtype==torch.float16
            else:
                if inputs.ndim!=3 or tuple(inputs.shape[1:])!=(model.nKlines,model.inputSize):
                    raise ValueError('Model input must have shape [batch, nKlines, inputSize]')
                if model.neuralNetworkType=='MLP':
                    hidden = torch.relu(model.hidden(inputs.flatten(start_dim=1)))
                elif model.neuralNetworkType=='CNN':
                    hidden = torch.relu(model.hidden(inputs.transpose(1,2))).mean(dim=2)
                elif model.neuralNetworkType=='RNN':
                    sequence,_ = model.hidden(inputs)
                    hidden = sequence[:,-1,:]
                else:
                    raise ValueError('Unsupported Research mixed-training model')
                used_half = hidden.dtype==torch.float16
        if not used_half:
            raise RuntimeError('trainingPrecision=16 has no supported FP16 hidden operation on '+str(self.device))
        with torch.autocast(device_type=self.device.type,enabled=False):
            if isinstance(model,torch.nn.Sequential):
                output = hidden.float()
                for layer in layers[last:]:output = layer(output)
                return output
            return torch.sigmoid(model.output(hidden.float()))

    def validate_model(self, model, shape):
        parameters = tuple(model.parameters())
        if not parameters or any(parameter.dtype!=torch.float32 or parameter.device!=parameters[0].device
                                 for parameter in parameters):
            raise ValueError('Training model master parameters must remain FP32 on one device')
        actual = parameters[0].device
        if actual.type!=self.device.type or (self.device.index is not None and actual.index!=self.device.index):
            raise ValueError('Training precision and master parameters require the same device')
        if self.bits==16:
            try:
                with torch.no_grad():
                    output = self.forward(model,torch.zeros(shape,dtype=torch.float32,device=self.device))
                if output.dtype!=torch.float32 or not torch.isfinite(output).all().item():
                    raise RuntimeError('FP16 training requires a finite FP32 output head')
            except (RuntimeError,TypeError,ValueError) as error:
                raise RuntimeError('trainingPrecision=16 is unsupported for this model on '+str(self.device)+': '+str(error)) from error

    def step(self, loss, optimizer):
        if self.bits==32:
            loss.backward()
            optimizer.step()
        else:
            self.scaler.scale(loss).backward()
            # Nonfinite scaled gradients skip the update and lower the scale.
            self.scaler.step(optimizer)
            self.scaler.update()
