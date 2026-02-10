<div align="center">

# 🦠 BlobSPTG
### A Physarum-inspired Steiner Tree Solver & Visualization Tool

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-Active-success.svg)]()

<br />

<img src="media/Animation.gif" alt="BlobSPTG Animation" width="600">

<br />

<p align="center">
  <b>BlobSPTG</b> is an interactive Python application that visualizes a bio-inspired algorithm for solving the <b>Steiner Tree Problem</b> on graphs. 
  <br />
  Inspired by the nutrient transport networks of the slime mold <i>Physarum polycephalum</i>, this tool simulates pressure and conductivity dynamics to find optimal connections between terminal nodes.
</p>

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [The Algorithm](#-the-algorithm)
- [Configuration](#-configuration)
- [Contributing](#-contributing)

---

## 🧐 Overview

The **Steiner Tree Problem** asks for the shortest network connecting a specific set of "terminal" nodes within a graph. It is a classic NP-hard problem with applications in VLSI design, network routing, and phylogenetics.

**BlobSPTG** provides a graphical interface to:
1.  **Construct** grid-based graphs interactively.
2.  **Define** terminal nodes (the points you want to connect).
3.  **Simulate** the "Blob" algorithm in real-time.
4.  **Visualize** the emergence of the Steiner Tree as the "slime mold" optimizes its flow.

<div align="center">
  <img src="media/Blob_map.jpg" alt="Physarum Polycephalum Map" width="500">
  <p><i>Physarum polycephalum approximating a transport network (Biological Inspiration)</i></p>
</div>

---

## ✨ Features

*   **Interactive Grid Interface**: Click to add/remove nodes and toggle terminals (red nodes).
*   **Real-time Visualization**: Watch the algorithm evolve step-by-step as edges thicken and fade.
*   **Stein Instance Support**: Load `stein*.txt` graphs for benchmarks.
*   **Multithreading Support**: Run simulations via `MS3_PO_MT` (replay visualization).
*   **Customizable Parameters**: Tweak `M`, `K`, `modeProba`, and `modeRenfo` inside the GUI.
*   **MST Post-processing**: Includes a Minimum Spanning Tree refinement step for the final result.

---

## 🚀 Installation

### Prerequisites

*   Python 3.8 or higher
*   `pip` or `conda`

### Steps

1.  **Clone the repository**
    ```bash
    git clone https://github.com/VianneyGG/BlobSPTG.git
    cd BlobSPTG
    ```

2.  **Install dependencies**
    
    Using `pip`:
    ```bash
    pip install -r requirements.txt
    ```

    Or install in editable mode:
    ```bash
    pip install -e .
    ```

    Benchmarks (optional):
    ```bash
    pip install -e .[bench]
    ```

    Or using `conda`:
    ```bash
    conda env create -f environment.yml
    conda activate blobstpg
    ```

---

## 🎮 Usage

1.  **Launch the GUI**
    ```bash
    python gui.py
    ```

  Or directly:
  ```bash
  python -m blobstpg.gui_pygame
  ```

2.  **Build your Graph**
  *   **Left Click** on grid intersections to add nodes.
  *   **Left Click again** on a node to mark it as a **Terminal** (red).
  *   **Left Click a third time** to remove the node.
  *   **Right Click** toggles terminal <-> node quickly.

3.  **Run the Blob**
  *   Ensure you have at least **2 Terminal nodes** (red).
  *   Press **R** to run `MS3_PO` or **T** to run `MS3_PO_MT`.
  *   Use **Tab** to select a field and **Up/Down** to edit `M`/`K`.
  *   Use **Left/Right** to cycle `modeProba` and `modeRenfo`.
  *   Press **L** to load the `stein*.txt` path in config, or **G** to return to grid mode.

<div align="center">
  <img src="media/blob_gui.png" alt="GUI Screenshot" width="700">
</div>

---

## 🧠 The Algorithm

<div align="center">
  <img src="media/Graph_Example.PNG" alt="Steiner Tree Problem Example" width="400">
  <p><i>Theoretical Example: Connecting terminals (black) via Steiner points (white)</i></p>
</div>

The core algorithm (`MS3_PO`) mimics the biological mechanism of *Physarum polycephalum*:

1.  **Initialization**: The graph edges are assigned initial conductivity values.
2.  **Pressure Calculation**: The algorithm solves a system of linear equations (Kirchhoff's laws) to determine "pressure" at each node, treating terminals as sources/sinks.
3.  **Conductivity Update**: Edge conductivities adapt based on the flow through them. High-flow edges widen (reinforcement), while low-flow edges wither (decay).
4.  **Convergence**: Over many iterations (`K`), the network evolves into a structure that efficiently connects the terminals, approximating the Steiner Tree.

<div align="center">
  <img src="media/algo.png" alt="MS3-PO Algorithm Pseudocode" width="600">
  <p><i>Algorithm 1: Multiple Sources Single Sink Physarum Optimization (MS³-PO)</i></p>
</div>

---

## ⚙️ Configuration

Inside the GUI, you can adjust the following:

| Parameter | Description | Default |
| :--- | :--- | :--- |
| **Simulations (M)** | Number of independent simulations to run (for statistical robustness). | `1` |
| **Evolutions (K)** | Number of iterations for the conductivity update loop. | `500` |
| **Execution** | Choose `MS3_PO` (R) or `MS3_PO_MT` (T). | `MS3_PO` |
| **Display** | Step-by-step playback via the callback. | `Steps` |
| **Proba Mode** | Probability mode for sink selection (`unif` or `weighted`). | `unif` |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1.  Fork the project
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

---

<div align="center">
  <sub>Built with ❤️ by VianneyGG</sub>
</div>
