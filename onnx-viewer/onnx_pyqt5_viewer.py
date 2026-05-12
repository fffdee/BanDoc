import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


@dataclass
class GraphNode:
    idx: int
    name: str
    op_type: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, str]


class ZoomableGraphicsView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene) -> None:
        super().__init__(scene)
        self._zoom = 1.0
        self._zoom_step = 1.15
        self._zoom_min = 0.1
        self._zoom_max = 10.0
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, event) -> None:
        angle = event.angleDelta().y()
        if angle == 0:
            event.ignore()
            return
        factor = self._zoom_step if angle > 0 else (1.0 / self._zoom_step)
        self._apply_zoom(factor)
        event.accept()

    def _apply_zoom(self, factor: float) -> None:
        new_zoom = self._zoom * factor
        new_zoom = max(self._zoom_min, min(self._zoom_max, new_zoom))
        factor = new_zoom / self._zoom
        if abs(factor - 1.0) < 1e-6:
            return
        self.scale(factor, factor)
        self._zoom = new_zoom

    def zoom_in(self) -> None:
        self._apply_zoom(self._zoom_step)

    def zoom_out(self) -> None:
        self._apply_zoom(1.0 / self._zoom_step)

    def fit_scene(self, rect) -> None:
        self.resetTransform()
        self.fitInView(rect, Qt.KeepAspectRatio)
        self._zoom = max(self.transform().m11(), 1e-6)


class ONNXViewerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ONNX 数据解析上位机 (PyQt5)")
        self.resize(1400, 900)

        self.model: onnx.ModelProto | None = None
        self.graph_nodes: List[GraphNode] = []
        self.initializer_cache: Dict[str, np.ndarray] = {}
        self.param_names: List[str] = []

        self._setup_ui()

    def _setup_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        top_bar = QHBoxLayout()
        self.open_btn = QPushButton("加载 ONNX 模型")
        self.open_btn.clicked.connect(self.load_model)
        top_bar.addWidget(self.open_btn)

        self.model_path_label = QLabel("未加载模型")
        self.model_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top_bar.addWidget(self.model_path_label, 1)
        main_layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, 1)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.addWidget(QLabel("模型信息"))

        self.model_info_text = QTextEdit()
        self.model_info_text.setReadOnly(True)
        left_layout.addWidget(self.model_info_text, 1)

        left_layout.addWidget(QLabel("网络节点列表"))
        self.node_table = QTableWidget(0, 4)
        self.node_table.setHorizontalHeaderLabels(["序号", "节点名", "OpType", "输出数量"])
        self.node_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.node_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.node_table.itemSelectionChanged.connect(self.on_node_selected)
        left_layout.addWidget(self.node_table, 2)

        splitter.addWidget(left_widget)

        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.addWidget(QLabel("网络结构图"))

        self.scene = QGraphicsScene()
        self.graph_view = ZoomableGraphicsView(self.scene)
        self.graph_view.setRenderHint(QPainter.Antialiasing)
        self.graph_view.setDragMode(QGraphicsView.ScrollHandDrag)

        graph_ctrl = QHBoxLayout()
        zoom_out_btn = QPushButton("缩小")
        zoom_out_btn.clicked.connect(self.graph_view.zoom_out)
        graph_ctrl.addWidget(zoom_out_btn)

        zoom_in_btn = QPushButton("放大")
        zoom_in_btn.clicked.connect(self.graph_view.zoom_in)
        graph_ctrl.addWidget(zoom_in_btn)

        fit_btn = QPushButton("适配")
        fit_btn.clicked.connect(self._fit_graph_to_view)
        graph_ctrl.addWidget(fit_btn)
        graph_ctrl.addWidget(QLabel("滚轮缩放，按住左键拖拽平移"), 1)
        center_layout.addLayout(graph_ctrl)
        center_layout.addWidget(self.graph_view, 1)

        splitter.addWidget(center_widget)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.addWidget(QLabel("参数列表"))

        self.param_table = QTableWidget(0, 8)
        self.param_table.setHorizontalHeaderLabels(
            ["参数名", "类型", "形状", "元素数", "字节数", "最小值", "最大值", "均值"]
        )
        self.param_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.param_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.param_table.itemSelectionChanged.connect(self.on_param_selected)
        right_layout.addWidget(self.param_table, 2)

        right_layout.addWidget(QLabel("参数详情"))
        self.param_detail_text = QTextEdit()
        self.param_detail_text.setReadOnly(True)
        right_layout.addWidget(self.param_detail_text, 1)

        splitter.addWidget(right_widget)
        splitter.setSizes([330, 650, 420])

    def load_model(self) -> None:
        model_path, _ = QFileDialog.getOpenFileName(
            self, "选择 ONNX 文件", "", "ONNX Model (*.onnx)"
        )
        if not model_path:
            return

        try:
            model = onnx.load(model_path)
            onnx.checker.check_model(model)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", f"ONNX 模型解析失败:\n{exc}")
            return

        self.model = model
        self.model_path_label.setText(model_path)
        self._parse_graph()
        self._show_model_info()
        self._fill_node_table()
        self._draw_graph()
        self._fill_param_table()

    def _parse_graph(self) -> None:
        if self.model is None:
            return

        self.graph_nodes = []
        self.initializer_cache = {}
        self.param_names = []

        for idx, node in enumerate(self.model.graph.node):
            attr_map: Dict[str, str] = {}
            for a in node.attribute:
                attr_map[a.name] = self._format_attr(a)
            self.graph_nodes.append(
                GraphNode(
                    idx=idx,
                    name=node.name or f"{node.op_type}_{idx}",
                    op_type=node.op_type,
                    inputs=list(node.input),
                    outputs=list(node.output),
                    attrs=attr_map,
                )
            )

        for ini in self.model.graph.initializer:
            self.initializer_cache[ini.name] = numpy_helper.to_array(ini)
        self.param_names = list(self.initializer_cache.keys())

    @staticmethod
    def _format_attr(attr: onnx.AttributeProto) -> str:
        if attr.HasField("f"):
            return f"{attr.f:.6f}"
        if attr.HasField("i"):
            return str(attr.i)
        if attr.HasField("s"):
            try:
                return attr.s.decode("utf-8")
            except Exception:
                return repr(attr.s)
        if len(attr.floats) > 0:
            return f"floats[{len(attr.floats)}]"
        if len(attr.ints) > 0:
            return f"ints[{len(attr.ints)}]"
        if len(attr.strings) > 0:
            return f"strings[{len(attr.strings)}]"
        if len(attr.tensors) > 0:
            return f"tensors[{len(attr.tensors)}]"
        return "<complex>"

    def _show_model_info(self) -> None:
        if self.model is None:
            return
        graph = self.model.graph
        lines = [
            f"模型名称: {graph.name or 'N/A'}",
            f"IR 版本: {self.model.ir_version}",
            f"Opset: {self._get_opset_desc()}",
            f"节点数: {len(graph.node)}",
            f"参数数: {len(graph.initializer)}",
            "",
            "输入:",
        ]
        for inp in graph.input:
            lines.append(f"  - {inp.name}: {self._value_info_shape(inp)}")
        lines.append("")
        lines.append("输出:")
        for out in graph.output:
            lines.append(f"  - {out.name}: {self._value_info_shape(out)}")
        self.model_info_text.setPlainText("\n".join(lines))

    def _get_opset_desc(self) -> str:
        if self.model is None:
            return "N/A"
        if not self.model.opset_import:
            return "N/A"
        return ", ".join(
            f"{item.domain or 'ai.onnx'}:{item.version}"
            for item in self.model.opset_import
        )

    @staticmethod
    def _value_info_shape(value_info: onnx.ValueInfoProto) -> str:
        tensor_type = value_info.type.tensor_type
        dims = []
        for d in tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(str(d.dim_value))
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else:
                dims.append("?")
        return "[" + ", ".join(dims) + "]"

    def _fill_node_table(self) -> None:
        self.node_table.setRowCount(len(self.graph_nodes))
        for row, node in enumerate(self.graph_nodes):
            self.node_table.setItem(row, 0, QTableWidgetItem(str(node.idx)))
            self.node_table.setItem(row, 1, QTableWidgetItem(node.name))
            self.node_table.setItem(row, 2, QTableWidgetItem(node.op_type))
            self.node_table.setItem(row, 3, QTableWidgetItem(str(len(node.outputs))))
        self.node_table.resizeColumnsToContents()

    def _fill_param_table(self) -> None:
        self.param_table.setRowCount(len(self.param_names))
        for row, name in enumerate(self.param_names):
            arr = self.initializer_cache[name]
            stats = self._calc_stats(arr)
            dtype = str(arr.dtype)
            shape = str(list(arr.shape))
            elems = str(arr.size)
            nbytes = str(arr.nbytes)
            min_v, max_v, mean_v = stats

            self.param_table.setItem(row, 0, QTableWidgetItem(name))
            self.param_table.setItem(row, 1, QTableWidgetItem(dtype))
            self.param_table.setItem(row, 2, QTableWidgetItem(shape))
            self.param_table.setItem(row, 3, QTableWidgetItem(elems))
            self.param_table.setItem(row, 4, QTableWidgetItem(nbytes))
            self.param_table.setItem(row, 5, QTableWidgetItem(min_v))
            self.param_table.setItem(row, 6, QTableWidgetItem(max_v))
            self.param_table.setItem(row, 7, QTableWidgetItem(mean_v))
        self.param_table.resizeColumnsToContents()
        self.param_detail_text.clear()

    @staticmethod
    def _calc_stats(arr: np.ndarray) -> Tuple[str, str, str]:
        if arr.size == 0:
            return "N/A", "N/A", "N/A"
        try:
            if np.issubdtype(arr.dtype, np.number):
                arrf = arr.astype(np.float64)
                return (
                    f"{np.min(arrf):.6g}",
                    f"{np.max(arrf):.6g}",
                    f"{np.mean(arrf):.6g}",
                )
        except Exception:
            pass
        return "N/A", "N/A", "N/A"

    def _draw_graph(self) -> None:
        self.scene.clear()
        if not self.graph_nodes:
            return

        positions, level_map = self._layout_graph()

        for node in self.graph_nodes:
            x, y = positions[node.idx]
            self._add_graph_node_item(node, x, y)

        edges = self._build_edges()
        pen = QPen(QColor(120, 120, 120))
        pen.setWidth(2)
        for edge_idx, (src_idx, dst_idx) in enumerate(edges):
            if src_idx not in positions or dst_idx not in positions:
                continue
            self._add_graph_edge(
                src_idx, dst_idx, positions, level_map, edge_idx=edge_idx, base_pen=pen
            )

        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-50, -50, 50, 50))
        self._fit_graph_to_view()

    def _add_graph_edge(
        self,
        src_idx: int,
        dst_idx: int,
        positions: Dict[int, Tuple[float, float]],
        level_map: Dict[int, int],
        edge_idx: int,
        base_pen: QPen,
    ) -> None:
        sx, sy = positions[src_idx]
        dx, dy = positions[dst_idx]
        x1 = sx + 220
        x2 = dx

        # 端口做少量分散，减少多边同点进出时的重叠。
        src_lane = ((src_idx * 31 + dst_idx * 17) % 5) - 2
        dst_lane = ((dst_idx * 29 + src_idx * 13) % 5) - 2
        y1 = sy + 42 + src_lane * 6
        y2 = dy + 42 + dst_lane * 6

        src_level = level_map.get(src_idx, 0)
        dst_level = level_map.get(dst_idx, src_level + 1)
        span = max(1, dst_level - src_level)
        is_bypass = span > 1

        # 根据边的跨度和索引生成稳定的曲率偏移，避免同水平线重叠。
        lane_seed = ((src_idx * 37 + dst_idx * 19 + edge_idx * 11) % 7) - 3
        if lane_seed == 0:
            lane_seed = 1
        curve_mag = (10 + 4 * min(span, 3)) * lane_seed
        if is_bypass:
            curve_mag += 18 if curve_mag > 0 else -18

        edge_pen = QPen(base_pen)
        if is_bypass:
            edge_pen.setColor(QColor(95, 120, 170))

        path = QPainterPath()
        path.moveTo(x1, y1)
        if x2 > x1:
            ctrl_dx = max(60.0, (x2 - x1) * 0.35)
            path.cubicTo(
                x1 + ctrl_dx,
                y1 + curve_mag,
                x2 - ctrl_dx,
                y2 + curve_mag,
                x2,
                y2,
            )
        else:
            # 罕见的反向/同层连接，用折线绕开避免压在线上。
            detour_x = x1 + 80 + abs(curve_mag) * 0.3
            path.lineTo(detour_x, y1 + curve_mag)
            path.lineTo(detour_x, y2 + curve_mag)
            path.lineTo(x2, y2)
        self.scene.addPath(path, edge_pen)

    def _fit_graph_to_view(self) -> None:
        rect = self.scene.sceneRect()
        if rect.isEmpty():
            return
        self.graph_view.fit_scene(rect)

    def _add_graph_node_item(self, node: GraphNode, x: float, y: float) -> QGraphicsRectItem:
        width = 220
        height = 84
        rect_item = QGraphicsRectItem(x, y, width, height)
        rect_item.setPen(QPen(QColor(30, 30, 30), 1.5))
        rect_item.setBrush(QBrush(QColor(230, 240, 255)))
        self.scene.addItem(rect_item)

        title = QGraphicsSimpleTextItem(f"{node.op_type}", rect_item)
        title.setBrush(QBrush(QColor(10, 10, 10)))
        f = QFont()
        f.setBold(True)
        title.setFont(f)
        title.setPos(x + 8, y + 6)

        name = QGraphicsSimpleTextItem(node.name, rect_item)
        name.setBrush(QBrush(QColor(55, 55, 55)))
        name.setPos(x + 8, y + 28)

        io = QGraphicsSimpleTextItem(
            f"in:{len(node.inputs)}  out:{len(node.outputs)}", rect_item
        )
        io.setBrush(QBrush(QColor(70, 70, 70)))
        io.setPos(x + 8, y + 54)

        return rect_item

    def _build_edges(self) -> List[Tuple[int, int]]:
        output_to_node: Dict[str, int] = {}
        for node in self.graph_nodes:
            for out_name in node.outputs:
                if out_name:
                    output_to_node[out_name] = node.idx

        edges: List[Tuple[int, int]] = []
        for node in self.graph_nodes:
            for in_name in node.inputs:
                src = output_to_node.get(in_name)
                if src is not None:
                    edges.append((src, node.idx))
        return edges

    def _layout_graph(self) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, int]]:
        indegree = {node.idx: 0 for node in self.graph_nodes}
        next_nodes: Dict[int, List[int]] = {node.idx: [] for node in self.graph_nodes}
        for src, dst in self._build_edges():
            indegree[dst] += 1
            next_nodes[src].append(dst)

        queue = [idx for idx, deg in indegree.items() if deg == 0]
        level_map: Dict[int, int] = {idx: 0 for idx in queue}
        visited_count = 0
        p = 0
        while p < len(queue):
            cur = queue[p]
            p += 1
            visited_count += 1
            for nxt in next_nodes[cur]:
                indegree[nxt] -= 1
                level_map[nxt] = max(level_map.get(nxt, 0), level_map[cur] + 1)
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited_count != len(self.graph_nodes):
            # 存在环或残余节点时，给未覆盖节点默认层级
            for node in self.graph_nodes:
                level_map.setdefault(node.idx, 0)

        level_to_nodes: Dict[int, List[int]] = {}
        for idx, level in level_map.items():
            level_to_nodes.setdefault(level, []).append(idx)

        x_gap = 300
        y_gap = 140
        positions: Dict[int, Tuple[float, float]] = {}
        for level in sorted(level_to_nodes.keys()):
            nodes = sorted(level_to_nodes[level])
            for row, node_idx in enumerate(nodes):
                x = level * x_gap
                y = row * y_gap
                positions[node_idx] = (x, y)
        return positions, level_map

    def on_param_selected(self) -> None:
        if not self.param_table.selectedItems():
            return
        row = self.param_table.currentRow()
        if row < 0 or row >= len(self.param_names):
            return
        name = self.param_names[row]
        arr = self.initializer_cache[name]

        preview_count = min(32, arr.size)
        flat = arr.flatten()
        preview = flat[:preview_count]
        preview_str = np.array2string(preview, separator=", ", threshold=preview_count)
        if arr.size > preview_count:
            preview_str += "\n... (已截断)"

        text = [
            f"参数名: {name}",
            f"dtype: {arr.dtype}",
            f"shape: {list(arr.shape)}",
            f"元素个数: {arr.size}",
            f"字节大小: {arr.nbytes}",
            "",
            "前 32 个元素预览:",
            preview_str,
        ]
        self.param_detail_text.setPlainText("\n".join(text))

    def on_node_selected(self) -> None:
        if not self.node_table.selectedItems():
            return
        row = self.node_table.currentRow()
        if row < 0 or row >= len(self.graph_nodes):
            return
        node = self.graph_nodes[row]
        attr_text = "\n".join([f"  - {k}: {v}" for k, v in node.attrs.items()]) or "  - 无"
        text = [
            f"节点名: {node.name}",
            f"OpType: {node.op_type}",
            f"输入: {list(node.inputs)}",
            f"输出: {list(node.outputs)}",
            "属性:",
            attr_text,
        ]
        self.model_info_text.setPlainText("\n".join(text))


def main() -> None:
    app = QApplication(sys.argv)
    window = ONNXViewerWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
