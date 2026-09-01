from __future__ import annotations

import numpy as np

from hailo_platform import (
    ConfigureParams,
    FormatType,
    HailoStreamInterface,
    HEF,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams,
    VDevice,
)


class HailoInfer:
    """Keep the Hailo network group and infer pipeline alive between frames."""

    def __init__(self, hef_path: str):
        self.hef = None
        self.target = None
        self._activation = None
        self._pipeline_context = None
        self._pipeline = None
        try:
            self.hef = HEF(hef_path)
            self.target = VDevice()
            params = ConfigureParams.create_from_hef(hef=self.hef, interface=HailoStreamInterface.PCIe)
            self.network_group = self.target.configure(self.hef, params)[0]
            self.ng_params = self.network_group.create_params()
            self.input_info = self.hef.get_input_vstream_infos()[0]
            self.input_h, self.input_w, _ = self.input_info.shape
            in_params = InputVStreamParams.make(self.network_group, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(self.network_group, format_type=FormatType.FLOAT32)
            self._activation = self.network_group.activate(self.ng_params)
            self._activation.__enter__()
            self._pipeline_context = InferVStreams(self.network_group, in_params, out_params)
            self._pipeline = self._pipeline_context.__enter__()
        except Exception:
            self.release()
            raise

    def run(self, image: np.ndarray):
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)
        try:
            return self._pipeline.infer({self.input_info.name: image})
        except Exception as exc:  # HailoRT errors should not kill the web server.
            print(f"Hailo inference error: {exc}", flush=True)
            return None

    def release(self) -> None:
        for resource in (getattr(self, "_pipeline_context", None), getattr(self, "_activation", None)):
            if resource is not None:
                try:
                    resource.__exit__(None, None, None)
                except Exception:
                    pass
        self._pipeline_context = None
        self._activation = None
        try:
            if self.target is not None:
                self.target.release()
        except Exception:
            pass
        self.target = None
