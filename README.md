# Steiner Tree  Sovler by Blob simulation

## Steiner Tree Problem in Graphs (STPG)
The Steiner tree problem in Graph : Given a non-directed connected graph with non negative weighted edges composed of G vertices, and a subset T (terminals) of these vertices, find a tree of minimum weight that contains all terminal vertices but may include additional vertices.

### Example :
![Steiner Tree Example](/media/Graph_Example.PNG)

This graph shows an optimal solution for the Steiner tree problem, with v1, v2, v3 and v5 as terminal nodes

## The Blob (Physarium Polycephalum)
![US roads by a blob](/media/Blob_map.jpg)
The Blob is a single-celled organism that can solve complex problems such as finding the shortest path in a maze or optimizing networks. It has been used as a model for studying decision-making processes and network optimization.

## Blob Simulation for Steiner Tree Problem
in this project, we simulate the Blob's behavior to solve the Steiner tree problem in graphs. The Blob's growth and movement are modeled to find an optimal Steiner tree by simulating its exploration of the graph.

---

## Physarum Solver: Principle and Mathematical Model

In the Physarum Solver, the graph is modeled as a network where each edge carries a protoplasmic flux. For the shortest path problem, two terminals represent nutrient sources for *Physarum polycephalum*: one as the source node and the other as the sink node. Protoplasmic flux enters the graph at the source and exits at the sink. Each vertex has an associated pressure, and the flux $ Q_{ij} $ through edge $(i, j)$ is proportional to the pressure difference between its endpoints, following the Hagen-Poiseuille equation:

$ Q_{ij} = D_{ij} / c_{ij} \cdot (p_i - p_j) $
$ D_{ij} = \frac{\pi r_{ij}^4}{8\xi} $ (1)

where:
- $ D_{ij} $ is the edge conductivity,
- $ c_{ij} $ is the edge length,
- $ p_i, p_j $ are the pressures at vertices $ i $ and $ j $,
- $ r_{ij} $ is the edge radius,
- $ \xi $ is the viscosity coefficient.

The conductivity update equation describes how the tube thickness (and thus conductivity) evolves:

$ \frac{d}{dt} D_{ij} = \alpha |Q_{ij}| - \mu D_{ij} $  (8)

where $ \alpha $ and $ \mu $ are positive constants. This means conductivities increase on edges with higher flux, reflecting the biological mechanism where Physarum's tubes thicken with increased flow.

To update conductivities, pressures are first computed by enforcing conservation of flux at each vertex, leading to the network Poisson equation:

$ \sum_{i \in V(j)} D_{ij} / c_{ij} \cdot (p_i - p_j) =
\begin{cases}
-I_0, & j = \text{source} \\
+I_0, & j = \text{sink} \\
0, & \text{otherwise}
\end{cases}
$  (6)

where $ V(j) $ is the set of neighbors of $ j $, and $ I_0 $ is the total flux.
To ch


After calculating pressures (setting the sink node pressure to zero), fluxes and conductivities are updated iteratively. Edges with conductivity below a threshold $ \varepsilon $ are pruned. For the shortest path problem, this process converges to the unique shortest path. However, the standard Physarum Solver only handles two terminals; solving the Steiner Tree Problem (STPG) with multiple terminals requires new algorithmic adaptations.

## The algorithm

![Physarum Solver Algorithm](/media/algo.png)

## Installation
Vous pouvez utiliser Conda ou `pip`.

- Avec Conda (recommandé):
  1. Créez l'environnement et activez-le:
	  - `conda env create -f environment.yml`
	  - `conda activate BlobSPTG`
  2. Installez le paquet en mode éditable (si nécessaire):
	  - `pip install -e .`

- Avec pip uniquement:
  1. Assurez-vous d'avoir Python 3.9+ installé et accessible dans votre terminal.
  2. Installez les dépendances:
	  - `pip install -r requirements.txt`
  3. Installez le paquet en mode éditable (facultatif):
	  - `pip install -e .`

Ensuite, lancez l'interface graphique:
- `python gui.py`

### Dependencies
This project requires the following Python packages:
*   NumPy (for numerical operations)
*   SciPy (for the `scipy.sparse` module)
*   NetworkX (optional, for graph manipulation)
*   Matplotlib (optional, for visualization)
*   tqdm (optional, for progress bars in multi-process mode)

### Structure du projet

```
BlobSPTG/
├─ blobstpg/
│  ├─ algorithms/
│  │  ├─ __init__.py
│  │  ├─ ms3_po.py
│  │  └─ ms3_po_mt.py
│  ├─ core/
│  │  ├─ __init__.py
│  │  ├─ initialization.py
│  │  ├─ pressure.py
│  │  ├─ sink.py
│  │  ├─ tools.py
│  │  └─ update.py
│  └─ __init__.py
├─ gui.py
├─ requirements.txt
├─ environment.yml
├─ pyproject.toml
├─ tests/
└─ media/
```

Tous les algorithmes et fonctions sont désormais sous le package `blobstpg`. Les anciens modules ont été retirés pour éviter les duplications.

---

## GUI: Interface Graphique

L'application fournit une interface pour dessiner une grille de points, sélectionner des nœuds terminaux, et lancer le solveur Blob. Quelques captures:

- Vue simple:

	![Simple GUI](/media/simple_gui.png)

- Graph en cours d'exécution (exemple):

	![Graph GUI](/media/graph_gui.png)

- Contrôles de l'interface:

	![GUI Controls](/media/blob_gui.png)

### Utilisation

1. Lancez `python gui.py`.
2. À gauche, utilisez les contrôles:
	 - `Grid Size`: taille de la grille (nombre d'intersections par dimension).
	 - `Connection Radius`: rayon de connexion entre nœuds voisins (contrôle la densité d'arêtes).
	 - `Random Nodes` puis `Generate Random`: génère aléatoirement des nœuds sur la grille.
	 - `Fill Grid`: remplit toutes les intersections comme nœuds.
	 - `Run Blob`: ouvre une fenêtre de configuration (itérations, paramètres α, μ, δ, ε, etc.) et lance le solveur.
3. Cliquez dans la grille pour ajouter/retirer des nœuds; Shift+clic (si prévu) peut marquer des terminaux selon la configuration interne.
4. La progression s’affiche par « Step: » et le graphe est mis à jour périodiquement.

Conseils:
- Réduisez `K` pour des essais rapides; augmentez `M` et utilisez `MS3_PO_MT` pour de meilleures solutions si votre machine a plusieurs cœurs.
- `modeRenfo="vieillesse"` intensifie la décroissance des arêtes peu utilisées, ce qui accélère la convergence visuelle.

### Code Structure

The code is organized into several modules in the `Fonctions` folder:

- `Initialisation.py`: Contains functions for initializing the graph and parameters.
- `Sink.py`: Contains functions for selecting the sink node.
- `Pression.py`: Contains functions for calculating new pressures based on the current state of the graph.
- `Update.py`: Contains functions for updating the graph based on the current pressures and fluxes.
- `Tools.py`: Contains utility functions, including the conversion from NetworkX graphs to NumPy arrays.
- `Outils.py`: Contains utility functions, including the conversion from NetworkX graphs to NumPy arrays (deprecated, replaced by `Tools.py`).


Les fichiers `blobstpg/algorithms/ms3_po.py` et `blobstpg/algorithms/ms3_po_mt.py` implémentent les algorithmes principaux. Le fichier `gui.py` fournit l'interface graphique.