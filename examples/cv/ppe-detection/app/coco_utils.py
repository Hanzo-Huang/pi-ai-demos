from __future__ import annotations

from copy import copy

import cv2
import numpy as np


class LetterBoxInfo:
    def __init__(self, shape, new_shape, ratio, dw, dh):
        self.origin_shape = shape
        self.new_shape = new_shape
        self.w_ratio = ratio
        self.h_ratio = ratio
        self.dw = dw
        self.dh = dh


class COCOTestHelper:
    """Letterbox and restore boxes using the R20-CV example's behavior."""

    def __init__(self) -> None:
        self.letter_box_info_list: list[LetterBoxInfo] = []

    def letter_box(self, image: np.ndarray, new_shape: tuple[int, int], pad_color=(0, 0, 0)) -> np.ndarray:
        shape = image.shape[:2]
        ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpadded = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
        dw = (new_shape[1] - new_unpadded[0]) / 2
        dh = (new_shape[0] - new_unpadded[1]) / 2
        if shape[::-1] != new_unpadded:
            image = cv2.resize(image, new_unpadded, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
        self.letter_box_info_list.append(LetterBoxInfo(shape, new_shape, ratio, dw, dh))
        return image

    def get_real_box(self, boxes: np.ndarray) -> np.ndarray:
        info = self.letter_box_info_list[-1]
        result = copy(boxes)
        result[:, 0] = np.clip((result[:, 0] - info.dw) / info.w_ratio, 0, info.origin_shape[1])
        result[:, 1] = np.clip((result[:, 1] - info.dh) / info.h_ratio, 0, info.origin_shape[0])
        result[:, 2] = np.clip((result[:, 2] - info.dw) / info.w_ratio, 0, info.origin_shape[1])
        result[:, 3] = np.clip((result[:, 3] - info.dh) / info.h_ratio, 0, info.origin_shape[0])
        return result
