import tensorflow as tf
from tensorflow.keras import layers,models

def build_tinylidar_net(input_shape=(1081,1)):
    model = models.Sequential()

    model.add(layers.Conv1D(24,268,strides = 4,activation = 'relu', input_shape=input_shape))
    model.add(layers.Conv1D(36,66,strides = 4, activation = 'relu', input_shape=(24,268)))
    model.add(layers.Conv1D(48,32,strides = 2, activation = 'relu', input_shape=(36,66)))
    model.add(layers.Conv1D(64,28,strides = 1, activation  = 'relu', input_shape=(48,32)))
    model.add(layers.Conv1D(64,28,strides=1, activation = 'relu'))

    model.add(layers.Flatten())

    model.add(layers.Dense(1792, activation='relu'))
    model.add(layers.Dense(100, activation='relu'))
    model.add(layers.Dense(50, activation='relu'))
    model.add(layers.Dense(10, activation='relu'))
    model.add(layers.Dense(2,activation='linear'))

    return model

model = build_tinylidar_net()

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

model.summary()





2025-09-17 18:48:12.377186: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
2025-09-17 18:48:12.377350: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2025-09-17 18:48:12.402215: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX_VNNI FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
2025-09-17 18:48:13.028784: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2025-09-17 18:48:13.028943: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/layers/convolutional/base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
  super().__init__(activity_regularizer=activity_regularizer, **kwargs)
2025-09-17 18:48:13.119915: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)
Traceback (most recent call last):
  File "/home/dsvill/Documents/dev/tinylidarnet/main.py", line 23, in <module>
    model = build_tinylidar_net()
  File "/home/dsvill/Documents/dev/tinylidarnet/main.py", line 10, in build_tinylidar_net
    model.add(layers.Conv1D(64,30,strides = 1, activation  = 'relu', input_shape=(48,32)))
    ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/models/sequential.py", line 122, in add
    self._maybe_rebuild()
    ~~~~~~~~~~~~~~~~~~~^^
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/models/sequential.py", line 149, in _maybe_rebuild
    self.build(input_shape)
    ~~~~~~~~~~^^^^^^^^^^^^^
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/layers/layer.py", line 231, in build_wrapper
    original_build_method(*args, **kwargs)
    ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/models/sequential.py", line 195, in build
    x = layer(x)
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/utils/traceback_utils.py", line 122, in error_handler
    raise e.with_traceback(filtered_tb) from None
  File "/home/dsvill/Documents/dev/tinylidarnet/venv/lib/python3.13/site-packages/keras/src/ops/operation_utils.py", line 221, in compute_conv_output_shape
    raise ValueError(
    ...<4 lines>...
    )
ValueError: Computed output size would be negative. Received `inputs shape=(None, 2, 48)`, `kernel shape=(30, 48, 64)`, `dilation_rate=[1]`.


