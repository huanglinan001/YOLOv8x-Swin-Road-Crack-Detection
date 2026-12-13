import ctypes as ct
from pathlib import Path
import torch

_F = ct.POINTER(ct.c_float)
_I = ct.POINTER(ct.c_int64)


class NativeKMNMS:
    def __init__(self, library=None):
        import sys
        filename = "kmnms_native.dll" if sys.platform == "win32" else "libkmnms_native.so"
        path = Path(library) if library else Path(__file__).with_name(filename)
        self.library = ct.CDLL(str(path.resolve()))
        self.run = self.library.kmnms_run
        self.run.argtypes = [_F, _F, _I, ct.c_int, ct.c_int, ct.c_float,
                             ct.c_int, _F, _F, _I, ct.POINTER(ct.c_int),
                             ct.POINTER(ct.c_char), ct.c_int]
        self.run.restype = ct.c_int

    @torch.no_grad()
    def __call__(self, boxes, scores, classes, num_clusters,
                 iou_threshold, max_iter=50):
        for name, tensor, dtype in [("boxes", boxes, torch.float32),
                                    ("scores", scores, torch.float32),
                                    ("classes", classes, torch.int64)]:
            if tensor.device.type != "cpu" or tensor.dtype != dtype:
                raise ValueError(f"{name} must be a CPU {dtype} tensor")
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("boxes must have shape (N,4)")
        if scores.ndim != 1 or classes.ndim != 1:
            raise ValueError("scores/classes must be one-dimensional")
        n = len(boxes)
        if len(scores) != n or len(classes) != n:
            raise ValueError("input lengths must match")
        if n > 2**31 - 1:
            raise ValueError("too many boxes")
        k, iterations = int(num_clusters), int(max_iter)
        if k < 1 or iterations < 1 or k > 2**31 - 1 or iterations > 2**31 - 1:
            raise ValueError("invalid K or max_iter")
        ob = torch.empty((n, 4), dtype=torch.float32)
        os = torch.empty(n, dtype=torch.float32)
        oc = torch.empty(n, dtype=torch.int64)
        count, error = ct.c_int(), ct.create_string_buffer(512)
        ptr = lambda tensor, kind: ct.cast(tensor.data_ptr(), kind)
        status = self.run(
            ptr(boxes, _F), ptr(scores, _F), ptr(classes, _I), n, k,
            float(iou_threshold), iterations, ptr(ob, _F), ptr(os, _F),
            ptr(oc, _I), ct.byref(count), error, len(error))
        if status:
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        return ob[:count.value], os[:count.value], oc[:count.value]

    @torch.no_grad()
    def postprocess_yolo(self, prediction, num_clusters, iou_threshold,
                         confidence_threshold=0.25, max_iter=50):
        """将形状为 (B, 4+nc, A) 的预测张量转为每张图的 N×6 检测结果。
        输入应为 CPU 上的 float32 张量，框坐标采用像素单位的 xywh 格式。
        每个候选框取分数最高的类别，输出包含 xyxy、置信度和类别编号。
        """
        if prediction.ndim != 3 or prediction.shape[1] < 5:
            raise ValueError("expected prediction shape (B,4+nc,A)")
        if prediction.device.type != "cpu" or prediction.dtype != torch.float32:
            raise ValueError("prediction must be CPU float32")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("invalid confidence threshold")
        results = []
        for image in prediction:
            rows = image.transpose(0, 1)
            scores, classes = rows[:, 4:].max(1)
            keep = scores >= confidence_threshold
            xywh = rows[keep, :4]
            boxes = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2,
                               xywh[:, :2] + xywh[:, 2:] / 2), 1).contiguous()
            b, s, c = self(boxes, scores[keep].contiguous(),
                           classes[keep].contiguous(), num_clusters,
                           iou_threshold, max_iter)
            results.append(torch.cat((b, s[:, None], c[:, None].float()), 1))
        return results
