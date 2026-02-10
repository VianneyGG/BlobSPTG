import argparse
import math
import os
import random
import threading
import queue
from dataclasses import dataclass

import numpy as np
import networkx as nx
import pygame

from blobstpg.algorithms import MS3_PO, MS3_PO_MT


MODE_PROBA_OPTIONS = ["unif", "weighted"]
MODE_RENFO_OPTIONS = ["simple", "vieillesse"]
CONTROL_WIDTH = 260
CONTROL_PADDING = 16
CONTROL_GAP = 10
BUTTON_HEIGHT = 32
SLIDER_HEIGHT = 18


@dataclass
class RuntimeConfig:
    grid_size: int = 10
    cell_size: int = 50
    radius: float = 1.5
    node_radius: int = 6
    m: int = 1
    k: int = 500
    alpha: float = 0.15
    mu: float = 1.0
    delta: float = 0.2
    epsilon: float = 1e-5
    mode_proba: str = "unif"
    mode_renfo: str = "simple"
    stein_path: str = "tests/steinb1.txt"


class BlobPygameApp:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.graph_source = "grid"
        self.nodes = {}
        self.terminals = set()
        self.current_graph = None
        self.current_positions = {}
        self.current_terminals = set()
        self.step_queue = queue.Queue(maxsize=6)
        self.last_blob = None
        self.last_step = None
        self.is_running = False
        self.selected_field = 0
        self.fields = ["m", "k", "mode_proba", "mode_renfo"]
        self.screen = None
        self.clock = pygame.time.Clock()
        self.font = None
        self.window_width, self.window_height = self._calc_window_size()
        self.grid_origin = (0, 0)
        self.control_rect = pygame.Rect(0, 0, 0, 0)
        self.show_sidebar_rect = pygame.Rect(0, 0, 0, 0)
        self.button_rects = {}
        self.slider_rects = {}
        self.active_slider = None
        self.is_dragging = False
        self.sidebar_visible = True
        self.node_count = max(2, int(0.6 * (self.config.grid_size + 1) ** 2))

    def _calc_window_size(self):
        default_cell_size = 50
        grid_px = self.config.grid_size * default_cell_size
        width = max(900, grid_px + CONTROL_WIDTH + 40)
        height = max(700, grid_px + 140)
        return width, height

    def _update_grid_origin(self):
        control_width = CONTROL_WIDTH if self.sidebar_visible else 0
        available_width = self.window_width - control_width - 40  # padding
        available_height = self.window_height - 40
        max_cell_w = available_width / (self.config.grid_size + 1)
        max_cell_h = available_height / (self.config.grid_size + 1)
        self.cell_size = min(max_cell_w, max_cell_h, 50.0)  # dynamic cell size, capped at 50
        grid_px = self.config.grid_size * self.cell_size
        origin_x = (self.window_width - control_width - grid_px) // 2
        origin_y = (self.window_height - grid_px) // 2
        origin_x = max(20, origin_x)
        origin_y = max(20, origin_y)
        self.grid_origin = (origin_x, origin_y)
        if self.sidebar_visible:
            self.control_rect = pygame.Rect(self.window_width - CONTROL_WIDTH, 0, CONTROL_WIDTH, self.window_height)
            self._build_control_layout()
        else:
            self.control_rect = pygame.Rect(0, 0, 0, 0)
            self.button_rects = {}
            self.slider_rects = {}
        self.show_sidebar_rect = pygame.Rect(self.window_width - 140, 12, 124, 28)

    def _build_control_layout(self):
        x = self.window_width - CONTROL_WIDTH + CONTROL_PADDING
        w = CONTROL_WIDTH - 2 * CONTROL_PADDING
        y = CONTROL_PADDING
        self.button_rects = {}
        self.slider_rects = {}

        def add_button(key):
            nonlocal y
            rect = pygame.Rect(x, y, w, BUTTON_HEIGHT)
            self.button_rects[key] = rect
            y += BUTTON_HEIGHT + CONTROL_GAP

        def add_slider(key):
            nonlocal y
            label_y = y
            y += 16
            rect = pygame.Rect(x, y, w, SLIDER_HEIGHT)
            self.slider_rects[key] = {"rect": rect, "label_y": label_y}
            y += SLIDER_HEIGHT + CONTROL_GAP

        add_button("toggle_sidebar")
        add_button("run")
        add_button("run_mt")
        add_button("clear")
        add_button("gen_random")
        add_button("auto_radius")
        add_button("toggle_proba")
        add_button("toggle_renfo")
        y += 4
        add_slider("grid_size")
        add_slider("node_count")
        add_slider("radius")
        add_slider("m")
        add_slider("k")

    def _slider_bounds(self, key):
        if key == "node_count":
            max_nodes = (self.config.grid_size + 1) ** 2
            return 1, max_nodes
        if key == "grid_size":
            return 5, 20
        if key == "radius":
            return 1.0, 5.0
        if key == "m":
            return 1, 50
        if key == "k":
            return 50, 3000
        return 0, 1

    def _slider_value(self, key):
        if key == "node_count":
            return self.node_count
        if key == "grid_size":
            return self.config.grid_size
        if key == "radius":
            return self.config.radius
        if key == "m":
            return self.config.m
        if key == "k":
            return self.config.k
        return 0

    def _set_slider_value(self, key, value):
        min_val, max_val = self._slider_bounds(key)
        clamped = max(min_val, min(max_val, value))
        if key in {"node_count", "m", "k", "grid_size"}:
            clamped = int(round(clamped))
        if key == "radius":
            clamped = round(clamped, 1)
        if key == "node_count":
            self.node_count = clamped
        elif key == "grid_size":
            old_size = self.config.grid_size
            self.config.grid_size = clamped
            if self.config.grid_size != old_size:
                self._update_grid_origin()
                if self.graph_source == "grid":
                    self._build_grid_graph()
                max_nodes = (self.config.grid_size + 1) ** 2
                if self.node_count > max_nodes:
                    self.node_count = max_nodes
        elif key == "radius":
            self.config.radius = clamped
            if self.graph_source == "grid":
                self._build_grid_graph()
        elif key == "m":
            self.config.m = max(1, clamped)
        elif key == "k":
            self.config.k = max(50, clamped)

    def _draw_button(self, rect, label, is_pressed=False, is_disabled=False):
        if is_disabled:
            bg = (70, 70, 70)
            fg = (170, 170, 170)
        else:
            bg = (52, 73, 94) if is_pressed else (44, 62, 80)
            fg = (236, 240, 241)
        pygame.draw.rect(self.screen, bg, rect, border_radius=6)
        pygame.draw.rect(self.screen, (25, 35, 45), rect, width=1, border_radius=6)
        text = self.font.render(label, True, fg)
        text_rect = text.get_rect(center=rect.center)
        self.screen.blit(text, text_rect)

    def _draw_key_hints(self):
        if not self.sidebar_visible:
            return
        hints = [
            "L: Load stein",
            "G: Grid",
            "Tab: Select",
            "Arrows: Adjust",
            "Esc: Quit",
        ]
        x = self.control_rect.left + CONTROL_PADDING
        y = self.control_rect.bottom - CONTROL_PADDING - len(hints) * 18
        for hint in hints:
            text = self.font.render(hint, True, (200, 210, 220))
            self.screen.blit(text, (x, y))
            y += 18

    def _draw_slider(self, rect, value, min_val, max_val, label):
        track_y = rect.centery
        pygame.draw.line(self.screen, (90, 110, 130), (rect.left, track_y), (rect.right, track_y), 4)
        if max_val > min_val:
            t = (value - min_val) / (max_val - min_val)
        else:
            t = 0
        thumb_x = int(rect.left + t * rect.width)
        pygame.draw.circle(self.screen, (236, 240, 241), (thumb_x, track_y), 7)
        label_text = self.font.render(label, True, (236, 240, 241))
        self.screen.blit(label_text, (rect.left, rect.top - 18))

    def _slider_value_from_pos(self, rect, pos, min_val, max_val):
        x = max(rect.left, min(rect.right, pos[0]))
        if rect.width == 0:
            return min_val
        t = (x - rect.left) / rect.width
        return min_val + t * (max_val - min_val)

    def _toggle_mode_proba(self):
        idx = MODE_PROBA_OPTIONS.index(self.config.mode_proba)
        self.config.mode_proba = MODE_PROBA_OPTIONS[(idx + 1) % len(MODE_PROBA_OPTIONS)]

    def _toggle_mode_renfo(self):
        idx = MODE_RENFO_OPTIONS.index(self.config.mode_renfo)
        self.config.mode_renfo = MODE_RENFO_OPTIONS[(idx + 1) % len(MODE_RENFO_OPTIONS)]

    def _generate_random_nodes(self, count):
        max_nodes = (self.config.grid_size + 1) ** 2
        count = max(1, min(max_nodes, count))
        self.nodes.clear()
        self.terminals.clear()
        self.graph_source = "grid"
        all_coords = [(r, c) for r in range(self.config.grid_size + 1) for c in range(self.config.grid_size + 1)]
        if count >= len(all_coords):
            selected = all_coords
        else:
            selected = random.sample(all_coords, count)
        for coord in selected:
            self.nodes[coord] = "node"
        if count >= 2:
            term_count = min(3, count)
            terminals = random.sample(selected, term_count)
            for coord in terminals:
                self.nodes[coord] = "terminal"
                self.terminals.add(coord)
        self.last_blob = None
        self.last_step = None
        self._build_grid_graph()

    def _compute_mst_radius(self):
        if len(self.nodes) < 2:
            return None
        coords = list(self.nodes.keys())
        g = nx.Graph()
        g.add_nodes_from(range(len(coords)))
        for i in range(len(coords)):
            r1, c1 = coords[i]
            for j in range(i + 1, len(coords)):
                r2, c2 = coords[j]
                dist = math.sqrt((r1 - r2) ** 2 + (c1 - c2) ** 2)
                g.add_edge(i, j, weight=dist)
        mst = nx.minimum_spanning_tree(g, weight="weight")
        if mst.number_of_edges() == 0:
            return None
        max_edge = max(d["weight"] for _, _, d in mst.edges(data=True))
        return max_edge

    def _parse_stein_file(self, path):
        with open(path, "r") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        n_vertices, n_edges = map(int, lines[0].split())
        edges = []
        for line in lines[1 : 1 + n_edges]:
            u, v, cost = map(int, line.split())
            edges.append((u - 1, v - 1, cost))
        terminals = []
        for line in lines[2 + n_edges :]:
            terminals.extend(map(int, line.split()))
        terminals = {t - 1 for t in terminals}
        return n_vertices, edges, terminals

    def _build_matrix_from_edges(self, n_vertices, edges):
        matrix = np.full((n_vertices, n_vertices), np.inf)
        for u, v, cost in edges:
            matrix[u, v] = cost
            matrix[v, u] = cost
        return matrix

    def _scale_positions(self, raw_pos):
        xs = [p[0] for p in raw_pos.values()]
        ys = [p[1] for p in raw_pos.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        padding = 60
        draw_w = self.window_width - 2 * padding
        draw_h = self.window_height - 2 * padding
        scaled = {}
        for idx, (x_val, y_val) in raw_pos.items():
            x = padding + (x_val - min_x) / span_x * draw_w
            y = padding + (y_val - min_y) / span_y * draw_h
            scaled[idx] = (int(x), int(y))
        return scaled

    def _load_stein_graph(self):
        path = self.config.stein_path
        if not os.path.isfile(path):
            print(f"Stein file not found: {path}")
            return False
        n_vertices, edges, terminals = self._parse_stein_file(path)
        matrix = self._build_matrix_from_edges(n_vertices, edges)
        g_nx = nx.Graph()
        g_nx.add_nodes_from(range(n_vertices))
        for u, v, cost in edges:
            g_nx.add_edge(u, v, weight=cost)
        pos = nx.spring_layout(g_nx, seed=42, weight="weight")
        self.current_graph = matrix
        self.current_positions = self._scale_positions(pos)
        self.current_terminals = set(terminals)
        self.last_blob = None
        self.last_step = None
        self.graph_source = "stein"
        return True

    def _build_grid_graph(self):
        node_list = list(self.nodes.keys())
        coord_to_index = {coord: i for i, coord in enumerate(node_list)}
        index_to_coord = {i: coord for i, coord in enumerate(node_list)}
        matrix = np.full((len(node_list), len(node_list)), np.inf)
        for i in range(len(node_list)):
            r1, c1 = node_list[i]
            for j in range(i + 1, len(node_list)):
                r2, c2 = node_list[j]
                dist = math.sqrt((r1 - r2) ** 2 + (c1 - c2) ** 2)
                if 0 < dist <= self.config.radius:
                    matrix[i, j] = dist
                    matrix[j, i] = dist
        positions = {}
        ox, oy = self.grid_origin
        for idx, (r, c) in index_to_coord.items():
            x = ox + c * self.cell_size
            y = oy + r * self.cell_size
            positions[idx] = (int(x), int(y))
        terminals = {coord_to_index[c] for c in self.terminals if c in coord_to_index}
        self.current_graph = matrix
        self.current_positions = positions
        self.current_terminals = terminals

    def _enqueue_step(self, blob_state, step_index):
        if not self.is_running:
            return
        try:
            self.step_queue.put_nowait((blob_state, step_index))
        except queue.Full:
            try:
                self.step_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.step_queue.put_nowait((blob_state, step_index))
            except queue.Full:
                pass

    def _start_run(self, use_mt):
        if self.is_running:
            return
        if self.graph_source == "grid":
            if len(self.terminals) < 2:
                print("Need at least 2 terminals for grid mode.")
                return
            if not self.nodes:
                print("No nodes placed.")
                return
            self._build_grid_graph()
        else:
            if self.current_graph is None or len(self.current_terminals) < 2:
                print("Load a stein graph with at least 2 terminals.")
                return
        self.is_running = True
        self.last_blob = None
        self.last_step = None

        if use_mt and os.name == "nt":
            print("MS3_PO_MT uses multiprocessing; falling back to MS3_PO on Windows.")
            use_mt = False

        def runner():
            try:
                algo = MS3_PO_MT if use_mt else MS3_PO
                algo(
                    self.current_graph,
                    set(self.current_terminals),
                    M=self.config.m,
                    K=self.config.k,
                    alpha=self.config.alpha,
                    mu=self.config.mu,
                    delta=self.config.delta,
                    epsilon=self.config.epsilon,
                    modeProba=self.config.mode_proba,
                    modeRenfo=self.config.mode_renfo,
                    display_result=True,
                    step_callback=self._enqueue_step,
                )
            finally:
                self.is_running = False

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()

    def _cycle_mode(self, direction):
        field = self.fields[self.selected_field]
        if field == "mode_proba":
            options = MODE_PROBA_OPTIONS
            idx = options.index(self.config.mode_proba)
            self.config.mode_proba = options[(idx + direction) % len(options)]
        elif field == "mode_renfo":
            options = MODE_RENFO_OPTIONS
            idx = options.index(self.config.mode_renfo)
            self.config.mode_renfo = options[(idx + direction) % len(options)]

    def _adjust_numeric(self, delta):
        field = self.fields[self.selected_field]
        if field == "m":
            self.config.m = max(1, self.config.m + delta)
        elif field == "k":
            self.config.k = max(10, self.config.k + delta)

    def _handle_keydown(self, event):
        if event.key == pygame.K_TAB:
            self.selected_field = (self.selected_field + 1) % len(self.fields)
        elif event.key == pygame.K_UP:
            step = 10 if event.mod & pygame.KMOD_SHIFT else 1
            self._adjust_numeric(step)
        elif event.key == pygame.K_DOWN:
            step = 10 if event.mod & pygame.KMOD_SHIFT else 1
            self._adjust_numeric(-step)
        elif event.key == pygame.K_RIGHT:
            self._cycle_mode(1)
        elif event.key == pygame.K_LEFT:
            self._cycle_mode(-1)
        elif event.key == pygame.K_r:
            self._start_run(use_mt=False)
        elif event.key == pygame.K_t:
            self._start_run(use_mt=True)
        elif event.key == pygame.K_c:
            self.nodes.clear()
            self.terminals.clear()
            self.last_blob = None
            self.last_step = None
        elif event.key == pygame.K_l:
            self._load_stein_graph()
        elif event.key == pygame.K_g:
            self.graph_source = "grid"
            self.last_blob = None
            self.last_step = None
        elif event.key == pygame.K_p:
            self._toggle_mode_proba()
        elif event.key == pygame.K_o:
            self._toggle_mode_renfo()

    def _nearest_grid_coord(self, pos):
        if self.sidebar_visible and pos[0] >= self.control_rect.left:
            return None
        x, y = pos
        ox, oy = self.grid_origin
        grid_px = self.config.grid_size * self.cell_size
        if x < ox - self.cell_size * 0.5 or y < oy - self.cell_size * 0.5:
            return None
        if x > ox + grid_px + self.cell_size * 0.5:
            return None
        if y > oy + grid_px + self.cell_size * 0.5:
            return None
        gx = (x - ox) / self.cell_size
        gy = (y - oy) / self.cell_size
        col = int(round(gx))
        row = int(round(gy))
        if not (0 <= row <= self.config.grid_size and 0 <= col <= self.config.grid_size):
            return None
        target_x = ox + col * self.cell_size
        target_y = oy + row * self.cell_size
        if abs(x - target_x) <= self.cell_size * 0.35 and abs(y - target_y) <= self.cell_size * 0.35:
            return (row, col)
        return None

    def _handle_mouse(self, event):
        if self.graph_source != "grid" or self.is_running:
            return
        coord = self._nearest_grid_coord(event.pos)
        if coord is None:
            return
        if event.button == 1:
            if coord not in self.nodes:
                self.nodes[coord] = "node"
            elif self.nodes[coord] == "node":
                self.nodes[coord] = "terminal"
                self.terminals.add(coord)
            else:
                self.nodes.pop(coord, None)
                self.terminals.discard(coord)
        elif event.button == 3:
            if coord in self.nodes and self.nodes[coord] == "node":
                self.nodes[coord] = "terminal"
                self.terminals.add(coord)
            elif coord in self.nodes and self.nodes[coord] == "terminal":
                self.nodes[coord] = "node"
                self.terminals.discard(coord)
        self.last_blob = None
        self.last_step = None

    def _handle_control_mouse(self, event):
        if not self.sidebar_visible:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.show_sidebar_rect.collidepoint(event.pos):
                    self.sidebar_visible = True
                    self._update_grid_origin()
                    return True
            return False
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.is_dragging:
                self.active_slider = None
                self.is_dragging = False
                return True
        if event.type == pygame.MOUSEMOTION and self.is_dragging and self.active_slider:
            info = self.slider_rects.get(self.active_slider)
            if info:
                rect = info["rect"]
                min_val, max_val = self._slider_bounds(self.active_slider)
                value = self._slider_value_from_pos(rect, event.pos, min_val, max_val)
                self._set_slider_value(self.active_slider, value)
            return True
        if not self.control_rect.collidepoint(event.pos):
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for key, rect in self.button_rects.items():
                if rect.collidepoint(event.pos):
                    if key == "toggle_sidebar":
                        self.sidebar_visible = False
                        self._update_grid_origin()
                    elif key == "run":
                        self._start_run(use_mt=False)
                    elif key == "run_mt":
                        self._start_run(use_mt=True)
                    elif key == "clear":
                        self.nodes.clear()
                        self.terminals.clear()
                        self.last_blob = None
                        self.last_step = None
                    elif key == "gen_random":
                        self._generate_random_nodes(self.node_count)
                    elif key == "auto_radius":
                        suggested = self._compute_mst_radius()
                        if suggested is not None:
                            self._set_slider_value("radius", suggested)
                    elif key == "toggle_proba":
                        self._toggle_mode_proba()
                    elif key == "toggle_renfo":
                        self._toggle_mode_renfo()
                    return True
            for key, info in self.slider_rects.items():
                rect = info["rect"]
                if rect.collidepoint(event.pos):
                    min_val, max_val = self._slider_bounds(key)
                    value = self._slider_value_from_pos(rect, event.pos, min_val, max_val)
                    self._set_slider_value(key, value)
                    self.active_slider = key
                    self.is_dragging = True
                    return True
        return True

    def _drain_steps(self):
        while not self.step_queue.empty():
            try:
                self.last_blob, self.last_step = self.step_queue.get_nowait()
            except queue.Empty:
                break

    def _draw_text(self, lines):
        x, y = 16, 16
        for line in lines:
            surface = self.font.render(line, True, (230, 230, 230))
            self.screen.blit(surface, (x, y))
            y += 22

    def _draw_control_panel(self):
        if not self.sidebar_visible:
            self._draw_button(self.show_sidebar_rect, "Show Sidebar")
            return
        pygame.draw.rect(self.screen, (28, 40, 55), self.control_rect)
        title = self.font.render("Controls", True, (236, 240, 241))
        self.screen.blit(title, (self.control_rect.left + CONTROL_PADDING, CONTROL_PADDING))

        self._draw_button(self.button_rects["toggle_sidebar"], "Hide Sidebar")
        self._draw_button(self.button_rects["run"], "Run MS3_PO (R)")
        self._draw_button(self.button_rects["run_mt"], "Run MS3_PO_MT (T)")
        self._draw_button(self.button_rects["clear"], "Clear (C)")
        self._draw_button(self.button_rects["gen_random"], "Generate Random")
        self._draw_button(self.button_rects["auto_radius"], "Auto Radius")
        proba_label = f"Proba: {self.config.mode_proba} (P)"
        renfo_label = f"Renfo: {self.config.mode_renfo} (O)"
        self._draw_button(self.button_rects["toggle_proba"], proba_label)
        self._draw_button(self.button_rects["toggle_renfo"], renfo_label)

        slider_labels = {
            "grid_size": f"Grid Size: {self.config.grid_size}",
            "node_count": f"Nodes: {self.node_count}",
            "radius": f"Radius: {self.config.radius:.1f}",
            "m": f"M: {self.config.m}",
            "k": f"K: {self.config.k}",
        }
        for key, info in self.slider_rects.items():
            rect = info["rect"]
            min_val, max_val = self._slider_bounds(key)
            value = self._slider_value(key)
            self._draw_slider(rect, value, min_val, max_val, slider_labels[key])
        self._draw_key_hints()

    def _draw_grid(self):
        ox, oy = self.grid_origin
        grid_px = self.config.grid_size * self.cell_size
        line_color = (70, 90, 110)
        for i in range(self.config.grid_size + 1):
            x = ox + i * self.cell_size
            y = oy + i * self.cell_size
            pygame.draw.line(self.screen, line_color, (x, oy), (x, oy + grid_px), 1)
            pygame.draw.line(self.screen, line_color, (ox, y), (ox + grid_px, y), 1)

    def _draw_nodes(self):
        for coord, state in self.nodes.items():
            r, c = coord
            ox, oy = self.grid_origin
            x = ox + c * self.cell_size
            y = oy + r * self.cell_size
            color = (192, 57, 43) if state == "terminal" else (15, 15, 15)
            pygame.draw.circle(self.screen, color, (int(x), int(y)), self.config.node_radius)

    def _draw_graph_edges(self):
        if self.current_graph is None:
            return
        edge_color = (70, 140, 180)
        n = self.current_graph.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                if np.isfinite(self.current_graph[i, j]):
                    p1 = self.current_positions.get(i)
                    p2 = self.current_positions.get(j)
                    if p1 and p2:
                        pygame.draw.line(self.screen, edge_color, p1, p2, 2)

    def _draw_blob(self):
        if self.last_blob is None:
            return
        blob = self.last_blob
        finite_mask = np.isfinite(blob)
        if not np.any(finite_mask):
            return
        max_cond = float(np.max(blob[finite_mask]))
        n = blob.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                cond = blob[i, j]
                if np.isfinite(cond) and cond > 1e-6:
                    p1 = self.current_positions.get(i)
                    p2 = self.current_positions.get(j)
                    if not p1 or not p2:
                        continue
                    width = 1
                    if max_cond > 1e-6:
                        width = int(1 + (cond / max_cond) * 5)
                    pygame.draw.line(self.screen, (154, 205, 50), p1, p2, width)

    def run(self):
        pygame.init()
        pygame.display.set_caption("BlobSPTG - Pygame GUI")
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        self.font = pygame.font.Font(None, 22)
        self._update_grid_origin()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    else:
                        self._handle_keydown(event)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if not self._handle_control_mouse(event):
                        self._handle_mouse(event)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self._handle_control_mouse(event)
                elif event.type == pygame.MOUSEMOTION:
                    self._handle_control_mouse(event)

            if self.graph_source == "grid":
                self._build_grid_graph()
            self._drain_steps()
            self.screen.fill((30, 45, 60))

            if self.graph_source == "grid":
                self._draw_grid()
                self._draw_graph_edges()
                self._draw_nodes()
            else:
                self._draw_graph_edges()
                for idx, pos in self.current_positions.items():
                    color = (192, 57, 43) if idx in self.current_terminals else (20, 20, 20)
                    pygame.draw.circle(self.screen, color, pos, self.config.node_radius)

            self._draw_blob()
            self._draw_control_panel()

            selected_label = self.fields[self.selected_field]
            lines = [
                f"Source: {self.graph_source} | Running: {self.is_running}",
                f"Selected: {selected_label}",
                f"M={self.config.m} | K={self.config.k}",
                f"modeProba={self.config.mode_proba} | modeRenfo={self.config.mode_renfo}",
            ]
            if self.last_step is not None:
                lines.append(f"Step: {self.last_step}")
            self._draw_text(lines)

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="BlobSPTG Pygame GUI")
    parser.add_argument("--stein", dest="stein_path", default=None, help="Path to stein*.txt file")
    args = parser.parse_args()
    config = RuntimeConfig()
    if args.stein_path:
        config.stein_path = args.stein_path
    app = BlobPygameApp(config)
    app.run()


if __name__ == "__main__":
    main()
