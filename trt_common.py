"""TensorRT engine wrapper used by steps 3-6. Works on raw device pointers, so the same class serves torch tensors
(step 3) and CuPy arrays (steps 4-6). Engines are built by build_engines.sh with trtexec."""
import tensorrt as trt

LOG = trt.Logger(trt.Logger.WARNING)


class Engine:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.engine = trt.Runtime(LOG).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load {path}")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.device_mb = self.engine.device_memory_size_v2 / 2**20 if hasattr(self.engine, "device_memory_size_v2") \
            else self.engine.device_memory_size / 2**20

    def dtype(self, name):
        return trt.nptype(self.engine.get_tensor_dtype(name))

    def set_inputs(self, ptrs_shapes):
        """{name: (device pointer, shape)} for every input."""
        for n, (p, shape) in ptrs_shapes.items():
            self.ctx.set_input_shape(n, tuple(shape))
            self.ctx.set_tensor_address(n, p)

    def out_shape(self, name):
        return tuple(self.ctx.get_tensor_shape(name))

    def set_output(self, name, ptr):
        self.ctx.set_tensor_address(name, ptr)

    def run(self, stream_ptr):
        if not self.ctx.execute_async_v3(stream_ptr):
            raise RuntimeError("execute_async_v3 failed")
