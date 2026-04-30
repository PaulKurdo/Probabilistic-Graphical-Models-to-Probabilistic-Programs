import dash
import json
import base64
import uuid
import copy
from dash import html, dcc, Input, Output, State, no_update
import dash_cytoscape as cyto
from collections import defaultdict, deque
import dash_ace
import subprocess
import tempfile
import sys, os
import pandas as pd
import numpy as np
from pathlib import Path
import torch
from ultralytics import YOLO
import cv2
from datetime import datetime
import easyocr

app = dash.Dash(__name__, suppress_callback_exceptions=True)
cyto.load_extra_layouts()

ocr_reader = easyocr.Reader(['en'])

hyperparam_num = 0
latent_num = 0
last_tap = None
cycle_flag = False

UPLOAD_DIR = "uploaded-datasets"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ROOT = Path.cwd()
MODEL_PATH_NODE = ROOT / "notebook-nodes" / "runs" / "detect" / "train" / "weights" / "best.pt"
MODEL_PATH_ARROW = ROOT / "notebook-arrow" / "runs" / "detect" / "train" / "weights" / "best.pt"
OUTPUT_DIR = ROOT / "images-detect" / "inference"
OUTPUT_DIR_IMAGE = OUTPUT_DIR / "full"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR_IMAGE.mkdir(parents=True, exist_ok=True)
IMG_SIZE = 640
CONF_THRESHOLD = 0.25

DISTRIBUTIONS = {
    "Bernoulli": ["probs"],
    "Binomial": ["total_count", "probs"],
    "Categorical": ["probs"],
    "Poisson": ["rate"],
    "Normal": ["loc", "scale"],
    "HalfNormal": ["scale"],
    "StudentT": ["df", "loc", "scale"],
    "Laplace": ["loc", "scale"],
    "Beta": ["concentration1", "concentration0"],
    "Gamma": ["concentration", "rate"],
    "InverseGamma": ["concentration", "rate"],
    "Exponential": ["rate"],
}

DIST_MAP = {
    "Bernoulli": "dist.BernoulliProbs",
    "Binomial": "dist.Binomial",
    "Categorical": "dist.Categorical",
    "Poisson": "dist.Poisson",
    "Normal": "dist.Normal",
    "HalfNormal": "dist.HalfNormal",
    "StudentT": "dist.StudentT",
    "Laplace": "dist.Laplace",
    "Beta": "dist.Beta",
    "Gamma": "dist.Gamma",
    "InverseGamma": "dist.InverseGamma",
    "Exponential": "dist.Exponential",
}

PARAM_LABELS = {
    "probs": "Probability of success",
    "total_count": "Number of trials",
    "rate": "Rate (λ)",
    "loc": "Mean (μ)",
    "scale": "Standard deviation (σ)",
    "df": "Degrees of freedom (ν)",
    "concentration": "Shape (α)",
    "concentration1": "Alpha (α)",
    "concentration0": "Beta (β)",
}

elements = [
    {
        "data": {"id": "plate-3abf389c-ac65-4ecd-986a-70fa78a4190a", "label": "Plate i", "type": "plate", "sample": "100"},
        "classes": "plate",
    },

    {
        "data": {"id": "var-3abf389c-ac65-4ecd-986a-70fa78a4188b", "label": "X", "parent": "plate-3abf389c-ac65-4ecd-986a-70fa78a4190a", "type": "var"},
        "classes": "var",
    },
    {
        "data": {"id": "var-3abf389c-ac65-4ecd-986a-70fa78a4177c", "label": "Y", "parent": "plate-3abf389c-ac65-4ecd-986a-70fa78a4190a", "type": "var observed"},
        "classes": "var observed",
    },

    {
        "data": {"id": "param-3abf389c-ac65-4ecd-986a-70fa78a4166d", "label": "theta", "type": "param"},
        "classes": "param",
    },

    {"data": {"source": "param-3abf389c-ac65-4ecd-986a-70fa78a4166d", "target": "var-3abf389c-ac65-4ecd-986a-70fa78a4188b", "type": "edge"}},
    {"data": {"source": "var-3abf389c-ac65-4ecd-986a-70fa78a4188b", "target": "var-3abf389c-ac65-4ecd-986a-70fa78a4177c", "type": "edge"}},
]

def uid(prefix):
        return f"{prefix}-{uuid.uuid4()}"

def image_to_graph(image_path):
    assert MODEL_PATH_NODE.exists(), f"Model (node) not found: {MODEL_PATH_NODE}"
    assert MODEL_PATH_ARROW.exists(), f"Model (arrow) not found: {MODEL_PATH_ARROW}"

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Node detection
    model_node = YOLO(MODEL_PATH_NODE)

    results_node = model_node.predict(
        source=str(image_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=device,
        save=True,
        project=str(OUTPUT_DIR),
        name="nodes",
        verbose=False,
    )

    annotated = results_node[0].plot()
    annotated = annotated[..., ::-1]

    #plt.figure(figsize=(8, 8))
    #plt.imshow(annotated)
    #plt.axis("off")
    #plt.title("YOLO Prediction")
    #plt.show()

    # Arrow detection
    model_arrow = YOLO(MODEL_PATH_ARROW)

    results_arrow = model_arrow.predict(
        source=str(image_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=device,
        save=True,
        project=str(OUTPUT_DIR),
        name="arrows",
        verbose=False,
    )

    annotated = results_arrow[0].plot()
    annotated = annotated[..., ::-1]

    #plt.figure(figsize=(8, 8))
    #plt.imshow(annotated)
    #plt.axis("off")
    #plt.title("YOLO Prediction")
    #plt.show()

    img = results_node[0].plot()
    img = results_arrow[0].plot(img=img)  # overlay arrows on nodes

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = f"{timestamp}.png"
    out_path = OUTPUT_DIR_IMAGE / image_name
    cv2.imwrite(str(out_path), img)

    #print(f"Output: {OUTPUT_DIR / 'result'}")

    # Read text from image
    img = cv2.imread(str(image_path))
    grey_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ocr_result = ocr_reader.readtext(
        grey_img,
        allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ",
        text_threshold=0.4,
        low_text=0.3,
        link_threshold=0.3,
        paragraph=False,
        detail=1, 
        min_size=1
    )

    res_arrow = results_arrow[0]
    res_node = results_node[0]

    arrow_heads = []
    arrow_bodies = []

    # axis-aligned arrow-heads
    if res_node.boxes is not None:
        for i in range(len(res_node.boxes)):
            cls = int(res_node.boxes.cls[i])
            label = res_node.names[cls]

            if label == "arrow-head":
                x1, y1, x2, y2 = res_node.boxes.xyxy[i].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                arrow_heads.append({
                    "center": (cx, cy),
                    "box": (x1, y1, x2, y2)
                })

    obb = res_arrow.obb

    for i in range(len(obb)):
        cls = int(obb.cls[i])
        label = res_arrow.names[cls]

        if label == "arrow":
            pts = obb.xyxyxyxy[i].reshape(4, 2).cpu().numpy()
            arrow_bodies.append({
                "pts": pts
            })

    #print(arrow_heads)
    #print(arrow_bodies)

    def arrow_endpoints_from_obb(pts):
        edges = [
            (pts[0], pts[1]),
            (pts[1], pts[2]),
            (pts[2], pts[3]),
            (pts[3], pts[0]),
        ]

        edge_data = []
        for p1, p2 in edges:
            length = np.linalg.norm(p2 - p1)
            midpoint = (p1 + p2) / 2
            edge_data.append((length, midpoint))

        edge_data.sort(key=lambda x: x[0])
        return edge_data[0][1], edge_data[1][1]
    
    def dist(p, q):
        return np.linalg.norm(np.array(p) - np.array(q))

    for arrow in arrow_bodies:
        if arrow_heads == []:
            arrow["tail"] = "null"
            arrow["head"] = "null"
            continue
        
        p1, p2 = arrow_endpoints_from_obb(arrow["pts"])

        # find nearest arrow-head
        nearest_head = min(
            arrow_heads,
            key=lambda h: min(dist(p1, h["center"]), dist(p2, h["center"]))
        )

        # decide direction
        if dist(p1, nearest_head["center"]) < dist(p2, nearest_head["center"]):
            tail, head = p2, p1
        else:
            tail, head = p1, p2

        arrow["tail"] = tail
        arrow["head"] = head

    def box_center(box):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        return sum(xs) / 4, sum(ys) / 4
    
    ocr_boxes = []

    # collect all read text from image
    for box, text, conf in ocr_result:
        cx, cy = box_center(box)
        ocr_boxes.append({
            "text": text,
            "center": (cx, cy),
            "conf": conf,
        })

    inc_labels = set()
    nodes = []

    # add nodes with generated information
    for i in range(len(res_node.boxes)):
        cls = int(res_node.boxes.cls[i])
        label = res_node.names[cls]

        if label in {"latent", "obs", "param"}:
            x1, y1, x2, y2 = res_node.boxes.xyxy[i].tolist()
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            center = (cx, cy)

            best_text = None
            best_dist = float("inf")

            for o in ocr_boxes:
                d = dist(center, o["center"])
                if d < best_dist:
                    best_dist = d
                    best_text = o

            # max distance
            max_dist = max(x2 - x1, y2 - y1) * 1.2
            text_label = best_text["text"] if best_dist < max_dist else label

            # assign text to nodes
            if text_label not in inc_labels:
                inc_labels.add(text_label)
            else:
                text_label = text_label+str(i)

            id = "var"
            if label == "param":
                id = "param"

            node_type = "var"
            if label == "obs":
                node_type = "var observed"
            elif label == "param":
                node_type = "param"

            nodes.append({
                "id": uid(id),
                "label": text_label,
                "type": node_type,
                "center": (cx, cy),
                "box": (x1, y1, x2, y2)
            })

    def closest_node(point, nodes):
        return min(nodes, key=lambda n: dist(point, n["center"]))
    
    edges = []
    edge_set = set()

    # create all edges
    for i, arrow in enumerate(arrow_bodies):
        if nodes == []:
            continue
            
        src = closest_node(arrow["tail"], nodes)
        tgt = closest_node(arrow["head"], nodes)

        if src["id"] == tgt["id"]:
            continue

        key = (src["id"], tgt["id"])
        if key in edge_set:
            continue

        edge_set.add(key)

        edges.append({
            "id": str(uuid.uuid4()),
            "source": src["id"],
            "target": tgt["id"]
        })
    
    # create all plates
    plates = []
    counter = 0
    for i in range(len(res_node.boxes)):
        label = res_node.names[int(res_node.boxes.cls[i])]

        if label == "plate":
            counter += 1
            x1, y1, x2, y2 = res_node.boxes.xyxy[i].tolist()

            plates.append({
                "id": uid("plate"),
                "label": "Plate"+str(counter),          
                "box": (x1, y1, x2, y2),
                "sample": "100"            # optional / configurable
            })

    def point_in_box(point, box):
        x, y = point
        x1, y1, x2, y2 = box
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def box_area(box):
        x1, y1, x2, y2 = box
        return (x2 - x1) * (y2 - y1)
    
    # plate assignment to nodes
    for node in nodes:
        containing = []

        for plate in plates:
            if point_in_box(node["center"], plate["box"]):
                containing.append(plate)

        if containing:
            # choose smallest plate
            smallest = min(containing, key=lambda p: box_area(p["box"]))
            node["plate_id"] = smallest["id"]
        else:
            node["plate_id"] = None

    #print(nodes)
    #print(edges)
    #print(plates)

    elements = []

    for plate in plates:
        elements.append({
            "data": {
                "id": plate["id"],
                "label": plate["label"],
                "type": "plate",
                "sample": "10"
            },
            "classes": "plate"
        })

    for node in nodes:
        data = {
            "id": node["id"],
            "label": node["label"],
            "type": node["type"]
        }

        if node["plate_id"] is not None:
            data["parent"] = node["plate_id"]

        elements.append({
            "data": data,
            "classes": node["type"]
        })

    for edge in edges:
        elements.append({
            "data": {
                "id": edge["id"],
                "source": edge["source"],
                "target": edge["target"],
                "type": "edge"
            }
        })

    # save graph file to json format
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_name = f"{timestamp}.json"
    output_graph = OUTPUT_DIR / json_name

    with open(output_graph, "w", encoding="utf-8") as f:
        json.dump(elements, f, indent=2, ensure_ascii=False)

    return output_graph

def list_uploaded_files():
    return sorted(
        f for f in os.listdir(UPLOAD_DIR)
        if os.path.isfile(os.path.join(UPLOAD_DIR, f))
    )

def id_to_label(elements, element_id):
    for el in elements:
        data = el.get("data", {})
        if data.get("id") == element_id:
            return data.get("label")
    return "Null"

def get_plates(elements):
    return [
        el for el in elements
        if el.get("data", {}).get("type") == "plate"
    ]

def remap_ids(elements):
    global last_tap
    new_elements = copy.deepcopy(elements)

    id_map = {}

    # generate new IDs
    for el in new_elements:
        data = el.get("data", {})

        if "id" in data:
            old_id = data["id"]
            new_id = old_id.split("-")[0] + "-" + str(uuid.uuid4())
            id_map[old_id] = new_id
            data["id"] = new_id

        # preserve classes
        el["classes"] = data.get("type", "")

    # remap all references
    for el in new_elements:
        data = el.get("data", {})

        # edges
        if "source" in data and data["source"] in id_map:
            data["source"] = id_map[data["source"]]

        if "target" in data and data["target"] in id_map:
            data["target"] = id_map[data["target"]]

        # plates
        if "parent" in data and data["parent"] in id_map:
            data["parent"] = id_map[data["parent"]]

        # node distribution info
        dist = data.get("dist")
        if isinstance(dist, dict):
            params = dist.get("params", {})
            for p, pval in params.items():
                if (
                    isinstance(pval, dict)
                    and pval.get("mode") == "ref"
                    and pval.get("ref") in id_map
                ):
                    pval["ref"] = id_map[pval["ref"]]

    last_tap = None

    return new_elements

def normalize_elements(elements):
    nodes = {}
    edges = []

    for el in elements:
        data = el.get("data", {})

        if "source" in data and "target" in data:
            edges.append((data["source"], data["target"]))
        elif "id" in data:
            nodes[data["id"]] = data

    return nodes, edges

def build_dependency_graph(nodes, edges):
    deps = defaultdict(set)
    indegree = {nid: 0 for nid in nodes}

    for src, tgt in edges:
        # only dependency edges into vars / observed vars
        if tgt in nodes and src in nodes:
            deps[src].add(tgt)
            indegree[tgt] += 1

    return deps, indegree

def topo_sort(nodes, deps, indegree):
    global cycle_flag

    q = deque([nid for nid, d in indegree.items() if d == 0])
    order = []

    while q:
        nid = q.popleft()
        order.append(nid)

        for nxt in deps.get(nid, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                q.append(nxt)

    if len(order) != len(nodes):
        #print("Cycle detected in graph")
        #raise ValueError("Cycle detected in graph")
        cycle_flag = True
    else:
        cycle_flag = False

    return order

def collect_plate_scopes(nodes):
    scopes = {}

    for nid, node in nodes.items():
        plates = []
        parent = node.get("parent")

        while parent:
            plates.append(parent)
            parent = nodes[parent].get("parent")

        scopes[nid] = list(reversed(plates))

    return scopes

def symbol(nid, nodes):
    label = nodes[nid].get("label", nid)
    return label.replace(" ", "_")

def lower_param(p, nodes):
    if p["mode"] == "value":
        return p["value"]
    else:
        return symbol(p["ref"], nodes)

def emit_node(nid, nodes, scopes):
    node = nodes[nid]
    lines = []

    name = node.get("label", "###")
    node_type = node.get("type", "")

    # hyperparameters
    if node_type == "param":
        value = node.get("value")
        value = value if value not in (None, "") else "###"

        lines.append(
            f'{name} = numpyro.param("{name}", {value})'
        )

    # nodes
    elif node_type.startswith("var"):
        dist = node.get("dist")

        if not isinstance(dist, dict):
            if "observed" in node_type:
                lines.append(
                    f'numpyro.sample("{name}", ## FILL DISTRIBUTION ##, obs=obs)'
                )
            else:
                lines.append(
                    f'{name} = numpyro.sample("{name}", ## FILL DISTRIBUTION ##)'
                )
            return lines

        # distribution name
        dist_name = dist.get("name")
        dist_ctor = DIST_MAP.get(dist_name, "###")

        # expected parameter names for this distribution
        expected_params = DISTRIBUTIONS.get(dist_name, [])

        raw_params = dist.get("params", {})

        params = []
        for p_name in expected_params:
            p = raw_params.get(p_name)
            if p is None:
                params.append("###")
            else:
                params.append(lower_param(p, nodes))

        dist_expr = f'{dist_ctor}({", ".join(params)})'

        # observed tags
        if "observed" in node_type:
            lines.append(
                f'numpyro.sample("{name}", {dist_expr}, obs=obs)'
            )
        else:
            lines.append(
                f'{name} = numpyro.sample("{name}", {dist_expr})'
            )

    return lines

def compile_to_numpyro(elements, user_code, data_path):
    nodes, edges = normalize_elements(elements)
    deps, indegree = build_dependency_graph(nodes, edges)
    order = topo_sort(nodes, deps, indegree)
    scopes = collect_plate_scopes(nodes)

    # split nodes into latent vs observed
    latent_nodes = []
    observed_nodes = []

    for nid in order:
        node_type = nodes[nid].get("type", "")
        if "observed" in node_type:
            observed_nodes.append(nid)
        else:
            latent_nodes.append(nid)

    body = []
    open_plates = []

    def ensure_plates(nid):
        for plate in scopes[nid]:
            if plate not in open_plates:
                p = nodes[plate]
                body.append("")
                body.append(
                    f'with numpyro.plate("{symbol(plate, nodes)}", {p["sample"]}):'
                )
                open_plates.append(plate)

    # process latent and hyperparams
    for nid in latent_nodes:
        ensure_plates(nid)
        indent = len(scopes[nid])
        for line in emit_node(nid, nodes, scopes):
            body.append("    " * indent + line)

    # user code insertion
    # find correct indent level
    user_indent = 0
    for nid in observed_nodes:
        ensure_plates(nid)
        user_indent = len(scopes[nid])

    if isinstance(user_code, str) and user_code.strip():
        body.append("    " * user_indent + "# User defined code")
        for line in user_code.splitlines():
            body.append("    " * user_indent + line)
        body.append("")

    # process observed latent
    for nid in observed_nodes:
        ensure_plates(nid)
        indent = len(scopes[nid])
        for line in emit_node(nid, nodes, scopes):
            body.append("    " * indent + line)

    imports = [
        "import jax",
        "import jax.numpy as jnp",
        "import pandas as pd",
        "import numpyro",
        "import numpyro.distributions as dist",
        "from numpyro.infer import MCMC, NUTS",
        "",
    ]

    # main model code
    model_def = (
        ["def model(obs):"]
        + ["    " + line for line in body]
        + [""]
    )

    # dataset loader
    dataset_block = []
    if data_path:
        dataset_block.append(f'DATASET_PATH = "{data_path}"')
        dataset_block.append("")
        if ".csv" in data_path:
            dataset_block.append("df = pd.read_csv(DATASET_PATH)")
            dataset_block.append("obs_data = jnp.array(df.iloc[:, 0].values)")
        elif ".npz" in data_path:
            dataset_block.append("obs_data = jnp.load(DATASET_PATH)")
        elif ".npy" in data_path:
            dataset_block.append("data = jnp.load(DATASET_PATH)")
            dataset_block.append("obs_data = data[list(data.keys())[0]]")
        else:
            dataset_block = []
            dataset_block.append(f'DATASET_PATH = "{data_path}" # File type not supported (allowed: .csv, .npy, .npz)')
            dataset_block.append("")
            dataset_block.append("obs_data = jnp.zeros(###)")
    else:
        dataset_block.append("obs_data = jnp.zeros(###)")

    main_block = [
        "if __name__ == '__main__':",
        "    rng_key = jax.random.PRNGKey(0)",
        "",
    ]

    main_block.extend("    " + line for line in dataset_block)

    main_block.extend([
        "",
        "    kernel = NUTS(model)",
        "    mcmc = MCMC(kernel, num_warmup=500, num_samples=1000)",
        "    mcmc.run(rng_key, obs=obs_data)",
        "    mcmc.print_summary()",
    ])

    return "\n".join(imports + model_def + main_block)

def remove_deleted_refs(elements, deleted_id):
    for el in elements:
        data = el.get("data", {})
        dist = data.get("dist")
        if not dist:
            continue

        params = dist.get("params", {})
        for pname, p in params.items():
            if p.get("mode") == "ref" and p.get("ref") == deleted_id:
                params[pname] = {
                    "mode": "value",
                    "value": "0"
                }

    return elements

default_stylesheet = [
    {
        "selector": "node",
        "style": {
            "label": "data(label)",
            "width": "50px",
            "height": "50px",
            "text-valign": "center",
            "text-halign": "center",
            "background-color": "#F5F5F5",
            "border-width": 2,
            "border-color": "#444",
            "font-size": 12,
        },
    },
    {
        "selector": "node.var",
        "style": {
            "shape": "ellipse",
        },
    },
    {
        "selector": "node.param",
        "style": {
            "shape": "rectangle",
            "background-color": "#FFD580",
        },
    },
    {
        "selector": "node.plate",
        "style": {
            "shape": "round-rectangle",
            "background-color": "#D0F0C0",
            "padding": "20px",
        },
    },
    {
        "selector": "edge",
        "style": {
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 1.0,
            "line-color": "#888",
            "target-arrow-color": "#888",
        },
    },
    {
        "selector": ":selected",
        "style": {
            "background-color": "#B6E3FF",
            "line-color": "#1E90FF",
            "target-arrow-color": "#1E90FF",
            "border-color": "#1E90FF",
            "border-width": 3,
        },
    },
    {
        "selector": "node.observed",
        "style": {
            "background-color": "#A3A3A3",
            "border-style": "dashed",
            "border-width": 4,
        },
    },
]

default_layout = {
    "name": "dagre",
    "rankDir": "TB",
    "rankSep": 90,
    "nodeSep": 60,
    "edgeSep": 10,
    "padding": 20,
}

app.layout = html.Div(
    [   
        html.Div(
            id="toast",
            className="toast toast-hidden",
            children=[
                html.Div(id="toast-message")
            ]
        ),
        dcc.Store(id="status-store"),
        dcc.Interval(id="toast-timer", interval=5000, n_intervals=0, disabled=True),

        html.H3("PGM to Probabilistic Program"),
        html.Button("Edge", id="edge-button", n_clicks=0),
        html.Button("Add Hyperparam", id="add-hyper", n_clicks=0),
        html.Button("Add Latent", id="add-latent", n_clicks=0),
        html.Button("Delete", id="delete-button", n_clicks=0),
        html.Button("Force Render", id="render-button", n_clicks=0),
        html.Div(
            [
                html.Button("Zoom In", id="zoom-in", n_clicks=0, className="zoom-btn"),
                html.Button("Zoom Out", id="zoom-out", n_clicks=0, className="zoom-btn"),
                html.Button("Reset Zoom", id="zoom-reset", n_clicks=0, className="zoom-btn"),
            ],
            className="zoom-toolbar",
        ),
        html.Div(id="edge-status", style={"margin": "10px 0", "fontWeight": "bold", "display": "none"}),
        html.Div(id="debug-output", style={"margin": "5px 0", "fontStyle": "italic", "display": "none"}),
        html.Div(
            id="cy-wrapper",
            n_clicks=0,
            children=[
                cyto.Cytoscape(
                    id="cytoscape",
                    elements=elements,
                    stylesheet=default_stylesheet,
                    layout=default_layout,
                    style={"width": "100%", "height": "600px", "margin-top": "10px"},
                ),
            ]
        ),
        html.Div(
            [
                html.Button("Export Graph", id="export-button"),
                dcc.Download(id="download-graph"),
                dcc.Upload(
                    id="import-upload",
                    children=html.Button("Import Graph"),
                    accept=".json",
                    multiple=False,
                ),
                dcc.Upload(
                    id="scan-image-upload",
                    children=html.Button("Scan Image"),
                    accept=".png,.jpg,.jpeg",
                    multiple=False,
                ),
            ],
            style={"marginTop": "10px", "display": "flex", "flexDirection": "row",},
        ),
        html.Hr(),
        html.Div(
            [
                html.Div(
                    [
                        html.H4("Plate Controls"),
                        dcc.Dropdown(
                            id="plate-selector",
                            options=[],
                            placeholder="Select a plate",
                            clearable=True,
                            style={"color": "black"}
                        ),

                        html.Br(),

                        html.Label("Plate Label"),
                        dcc.Input(id="plate-label", type="text"),

                        html.Br(),

                        html.Label("Sample Size"),
                        dcc.Input(id="plate-sample", type="text"),

                        html.Br(),
                        html.Br(),

                        html.Button("Create New Plate", id="create-plate", n_clicks=0),
                        html.Button("Update Plate", id="update-plate", n_clicks=0),
                        html.Button("Delete Plate", id="delete-plate", n_clicks=0),

                        html.Div(id="plate-status", style={"marginTop": "10px", "fontWeight": "bold", "display": "none"}),
                    ],
                    style={
                        "border": "1px solid #ccc",
                        "padding": "10px",
                        "marginTop": "10px",
                        "width": "400px",
                    },
                ),  
                html.Div(
                    [
                        html.H4("Selection Attributes"),

                        html.Div(id="attr-panel"),

                        html.Div(id="attr-status", style={"marginTop": "10px", "fontWeight": "bold", "display": "none"}),
                    ],
                    style={
                        "border": "1px solid #ccc",
                        "padding": "10px",
                        "marginTop": "10px",
                        "marginLeft": "20px",
                        "width": "450px",
                    },
                ),
                html.Div(
                    [
                        html.H4("Custom Code"),

                        dcc.Textarea(
                            id="user-code",
                            placeholder=(
                                "[Optional]\n"
                                "Write Python code to supplement compiled code\n"
                                "Example:\n"
                                "mean = u_i[:133] + v_i[:133]"
                            ),
                            style={
                                "width": "100%",
                                "height": "250px",
                                "fontFamily": "monospace",
                                "fontSize": "13px",
                            },
                        ),
                    ],
                    style={
                        "border": "1px solid #ccc",
                        "padding": "10px",
                        "marginTop": "10px",
                        "marginLeft": "20px",
                        "width": "450px",
                    },
                ),
                dcc.Store(id="dataset-path"),
                html.Div([
                    html.H4("Dataset"),
                    dcc.Upload(
                        id="dataset-upload",
                        children=html.Div("Upload Dataset (.csv, .npy, .npz)"),
                        accept=".csv,.npy,.npz",
                        style={
                            "border": "1px dashed gray",
                            "marginTop": "10px",
                            "marginLeft": "20px",
                            "marginBottom": "10px",
                            "padding": "10px",
                            "width": "390px"
                        },
                        multiple=False
                    ),
                    dcc.Dropdown(
                        id="dataset-dropdown",
                        placeholder="Select existing dataset",
                        clearable=True,
                        style={"color": "black"}
                    ),
                    html.Div("No dataset selected", id="dataset-info"),
                    html.Pre(
                        id="dataset-preview",
                        style={
                            "maxHeight": "200px",
                            "overflow": "auto",
                            "background": "#f8f8f8",
                            "padding": "10px",
                            "fontSize": "12px",
                            "color": "black"
                        },
                    ),
                ],
                style={
                        "border": "1px solid #ccc",
                        "padding": "10px",
                        "marginTop": "10px",
                        "marginLeft": "20px",
                        "width": "450px",
                },
                ),
            ],
            style={"display": "flex", "alignItems": "flex-start"},
        ),
        html.Hr(),
        html.Div([
            dash_ace.DashAceEditor(
                id='code-output',
                value='print("Hello World!")',
                theme='monokai',
                mode='python',
                tabSize=4,
                showPrintMargin=False,
                enableBasicAutocompletion=True,
                enableLiveAutocompletion=True,
                width='100%',
                height='400px',
            ),
        ]),
        html.Button("Run Model", id="run-button"),
        html.Span(id="run-status", style={"marginLeft": "10px"}),
        dcc.Store(id="run-flag", data=False),
        html.Pre(
            id="run-output",
            style={
                "whiteSpace": "pre-wrap",
                "background": "#111",
                "color": "#0f0",
                "padding": "10px",
                "height": "300px",
                "overflowY": "scroll",
            },
        ),
        dcc.Store(id="render-status", data=0),
        # Dummy items
        dcc.Input(id="param-label", style={"display": "none"}),
        dcc.Input(id="var-label", style={"display": "none"}),
        dcc.Dropdown(id="var-observed", options=[], style={"display": "none"}),
        dcc.Dropdown(id="var-plate", options=[], style={"display": "none"}),
    ]
)

@app.callback(
    Output("toast", "className"),
    Output("toast-message", "children"),
    Output("toast-timer", "disabled"),
    Output("toast-timer", "interval"),
    Input("status-store", "data"),
)
def update_toast(status):
    """
    status = {
      "type": "success" | "error" | "warning" | "info",
      "message": "text",
      "time": interval
    }
    """
    if not status:
        return "toast toast-hidden", no_update, True, 1000

    toast_class = f"toast toast-show toast-{status['type']}"
    return toast_class, status["message"], False, int(status["time"])

@app.callback(
    Output("toast", "className", allow_duplicate=True),
    Output("toast-timer", "disabled", allow_duplicate=True),
    Input("toast-timer", "n_intervals"),
    prevent_initial_call=True
)
def hide_toast(_):
    return "toast toast-hidden", True

@app.callback(
    Output("code-output", "value"),
    Input("cytoscape", "elements"),
    Input("user-code", "value"),
    Input("dataset-path", "data"),
)
def generate_code(elements, user_code, data_path):
    return compile_to_numpyro(elements, user_code, data_path)

@app.callback(
    Output("run-output", "children"),
    Output("run-status", "children"),
    Output("run-flag", "data"),
    Output("status-store", "data", allow_duplicate=True),
    Input("run-button", "n_clicks"),
    State("code-output", "value"),
    prevent_initial_call=True,
)
def run_generated_code(n_clicks, code):
    global cycle_flag

    if not code:
        return "No code to run.", "✅ Model finished", False, {"type": "success", "message": "Model Execution Completed", "time": "5000"}
    
    if cycle_flag:
        return f"❌ Error: Cycle detected in graph", f"❌ Error", False, {"type": "error", "message": "Cycle(s) Detected in Graph", "time": "5000"}

    try:
        # Write code to temp file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
        ) as f:
            f.write(code)
            filename = f.name

        # Run subprocess
        proc = subprocess.run(
            [sys.executable, filename],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )

        output = []
        if proc.stdout:
            output.append(proc.stdout)
        if proc.stderr:
            output.append(proc.stderr)
        if "Error" not in proc.stderr:
            return "\n\n".join(output) or "Process finished with no output.", "✅ Model finished", False, {"type": "success", "message": "Model Execution Completed", "time": "5000"}
        
        if "###" in code or "## FILL DISTRIBUTION ##" in code:
            return "\n\n".join(output) or "Process finished with no output.", "❌ Error", False, {"type": "warning", "message": "Code is likely missing distribution and/or parameters!", "time": "5000"}
        return "\n\n".join(output) or "Process finished with no output.", "❌ Error", False, {"type": "error", "message": "Model Execution Failed", "time": "5000"}

    except subprocess.TimeoutExpired:
        return "❌ Execution timed out.", f"❌ Error", False, {"type": "error", "message": "Model Execution Timed Out", "time": "5000"}

    except Exception as e:
        return f"❌ Error: {e}", f"❌ Error", False, {"type": "error", "message": "Model Execution Failed", "time": "5000"}
    
@app.callback(
    Output("run-status", "children", allow_duplicate=True),
    Output("run-flag", "data", allow_duplicate=True),
    Output("run-button", "disabled", allow_duplicate=True),
    Output("status-store", "data"),
    Input("run-button", "n_clicks"),
    prevent_initial_call=True,
)
def run_status(n_clicks):
    global cycle_flag
    if cycle_flag:
        return no_update, no_update, no_update, no_update

    return "🔄 Running model…", True, True, {"type": "info", "message": "Model Execution Running...", "time": "30000"}

@app.callback(
    Output("run-button", "disabled"),
    Input("run-flag", "data"),
)
def disable_run_button(running):
    return bool(running)

@app.callback(
    Output("dataset-info", "children"),
    Input("dataset-upload", "contents"),
    State("dataset-upload", "filename"),
    prevent_initial_call=True,
)
def save_uploaded_dataset(contents, filename):
    if not contents:
        return "No dataset uploaded"

    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)

    stored_path = os.path.join(UPLOAD_DIR, filename)

    try:
        with open(stored_path, "wb") as f:
            f.write(decoded)

        return f"Loaded dataset: {filename}"

    except Exception as e:
        return f"Failed to save dataset: {e}"
    
@app.callback(
    Output("dataset-dropdown", "options"),
    Input("dataset-upload", "contents"),
    prevent_initial_call=False,  # runs on page load
)
def update_dataset_dropdown(_):
    files = list_uploaded_files()
    return [
        {"label": f, "value": f}
        for f in files
    ]

@app.callback(
    Output("dataset-path", "data", allow_duplicate=True),
    Output("dataset-info", "children", allow_duplicate=True),
    Input("dataset-dropdown", "value"),
    prevent_initial_call=True,
)
def select_existing_dataset(filename):
    if not filename:
        return None, "No dataset selected"

    path = os.path.join(UPLOAD_DIR, filename).replace("\\", "/")
    return path, f"Selected existing dataset: {filename}"

@app.callback(
    Output("dataset-preview", "children"),
    Input("dataset-dropdown", "value"),
    prevent_initial_call=True,
)
def preview_dataset(filename):
    if not filename:
        return ""

    path = os.path.join(UPLOAD_DIR, filename)
    ext = os.path.splitext(filename)[1]

    try:
        if ext == ".csv":
            df = pd.read_csv(path, nrows=5)
            return (
                f"Type: CSV\n"
                f"Rows: {sum(1 for _ in open(path)) - 1}\n"
                f"Columns: {list(df.columns)}\n\n"
                f"Preview:\n{df.head().to_string(index=False)}"
            )

        elif ext == ".npy":
            arr = np.load(path, mmap_mode="r")
            return (
                f"Type: NPY\n"
                f"Shape: {arr.shape}\n"
                f"Dtype: {arr.dtype}"
            )

        elif ext == ".npz":
            data = np.load(path, mmap_mode="r")
            return (
                f"Type: NPZ\n"
                f"Arrays: {list(data.keys())}\n"
                + "\n".join(
                    f"{k}: shape={data[k].shape}, dtype={data[k].dtype}"
                    for k in data.keys()
                )
            )

    except Exception as e:
        return f"Failed to read dataset:\n{e}"

@app.callback(
    Output("cytoscape", "elements"),
    Output("edge-status", "children"),
    Output("user-code", "value"),
    Output("status-store", "data", allow_duplicate=True),
    Input("edge-button", "n_clicks"),
    Input("add-hyper", "n_clicks"),
    Input("add-latent", "n_clicks"),
    Input("delete-button", "n_clicks"),
    Input("import-upload", "contents"),
    Input("cytoscape", "tapNodeData"),
    Input("cytoscape", "tapNode"),
    Input("cytoscape", "tapEdgeData"),
    Input("scan-image-upload", "contents"),
    State("scan-image-upload", "filename"),
    State("import-upload", "filename"),
    State("cytoscape", "elements"),
    State("edge-status", "children"),
    State("user-code", "value"),
    prevent_initial_call=True,
)
def edge_mode(n_edge, n_hyper, n_latent, n_delete, import_contents, tapped_node, _, tapped_edge, image_contents, image_filename, import_filename, elements, status, var_code):
    global hyperparam_num
    global latent_num
    global last_tap

    #print(elements)

    ctx = dash.callback_context

    if not ctx.triggered:
        return elements, status, var_code, no_update

    trigger = ctx.triggered[0]["prop_id"]

    # Import file mode
    if trigger == "import-upload.contents":
        if not import_contents:
            return elements, status, var_code, no_update

        content_type, content_string = import_contents.split(",")
        decoded = base64.b64decode(content_string)

        try:
            payload = json.loads(decoded.decode("utf-8"))
        except Exception as e:
            return elements, f"Import failed: {e}", var_code, {"type": "error", "message": "Import failed!", "time": "5000"}

        if isinstance(payload, list):
            elements = payload
            user_code = None
        elif isinstance(payload, dict):
            elements = payload.get("elements", [])
            user_code = payload.get("user_code")
        else:
            return elements, "Import failed: invalid file format", var_code, {"type": "error", "message": "Import failed: invalid file format", "time": "5000"}

        for el in elements:
            data = el.get("data", {})

            if "type" in data:
                el["classes"] = data["type"]

            data.pop("_edge_order", None)

        elements = remap_ids(elements)

        return elements, f"Imported graph from {import_filename}", user_code, {"type": "success", "message": f"Imported graph from {import_filename}", "time": "5000"}
    
    # Scan image mode
    if trigger == "scan-image-upload.contents":
        if not image_contents:
            return elements, status, var_code, no_update
        
        # Decode image
        content_type, content_string = image_contents.split(",")
        decoded = base64.b64decode(content_string)

        # Save temp image
        suffix = os.path.splitext(image_filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(decoded)
            image_path = f.name

        try:
            graph_path = image_to_graph(image_path)
        except Exception as e:
            return elements, f"Scan failed: {e}", var_code, {"type": "error", "message": f"Scan failed: {e}", "time": "5000"}
        
        with open(graph_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, list):
            elements = payload
            user_code = None
        elif isinstance(payload, dict):
            elements = payload.get("elements", [])
            user_code = payload.get("user_code")
        else:
            return elements, "Import failed: invalid file format", var_code, {"type": "error", "message": "Scan failed: invalid file format", "time": "5000"}

        for el in elements:
            data = el.get("data", {})

            if "type" in data:
                el["classes"] = data["type"]

            data.pop("_edge_order", None)

        elements = remap_ids(elements)

        return elements, f"Scanned image to graph from {image_filename}", user_code, {"type": "success", "message": f"Scanned image {image_filename} to graph", "time": "5000"}

    # Delete item mode
    if trigger == "delete-button.n_clicks":

        print(tapped_node, tapped_edge)
        print(trigger)
        print(last_tap)

        # Delete edge if one is selected
        if tapped_edge and last_tap["type"] == "edge":
            src = tapped_edge["source"]
            tgt = tapped_edge["target"]
            
            deleted_src = id_to_label(elements, src)
            deleted_tgt = id_to_label(elements, tgt)

            elements = [
                el for el in elements
                if not (
                    "source" in el.get("data", {}) and
                    el["data"]["source"] == src and
                    el["data"]["target"] == tgt
                )
            ]

            return elements, f"Deleted edge: {deleted_src} → {deleted_tgt}", var_code, {"type": "info", "message": f"Deleted edge: {deleted_src} → {deleted_tgt}", "time": "3000"}

        # Delete node if one is selected
        if tapped_node:
            node_id = tapped_node["id"]

            if tapped_node['type'] == 'plate':
                return elements, "Cannot delete plates", var_code, {"type": "info", "message": "Cannot delete plates, use plate control panel", "time": "5000"}
            
            deleted_str = id_to_label(elements, node_id)

            elements = [
                el for el in elements
                if not (
                    el.get("data", {}).get("id") == node_id or
                    el.get("data", {}).get("source") == node_id or
                    el.get("data", {}).get("target") == node_id
                )
            ]

            elements = remove_deleted_refs(elements, node_id)

            return elements, f"Deleted node: {deleted_str} (and incident edges)", var_code, {"type": "info", "message": f"Deleted node: {deleted_str} (and incident edges)", "time": "3000"}

        return elements, "Delete: no node or edge selected", var_code, {"type": "info", "message": "No node or edge selected to delete", "time": "5000"}

    # Add hyperparameter node
    if trigger == "add-hyper.n_clicks":
        new_id = f"hyper_{hyperparam_num}"
        hyperparam_num += 1
        elements.append({
            "data": {"id": "param-"+str(uuid.uuid4()), "label": new_id, "type": "param"},
            "classes": "param",
        })
        return elements, f"Added hyperparameter node: {new_id}", var_code, {"type": "success", "message": f"Added hyperparameter node: {new_id}", "time": "3000"}

    # Add latent node
    if trigger == "add-latent.n_clicks":
        new_id = f"latent_{latent_num}"
        latent_num += 1
        elements.append({
            "data": {"id": "var-"+str(uuid.uuid4()), "label": new_id, "type": "var"},
            "classes": "var",
        })
        return elements, f"Added latent node: {new_id}", var_code, {"type": "success", "message": f"Added latent node: {new_id}", "time": "3000"}

    # Enter edge mode
    if trigger == "edge-button.n_clicks":
        if status == "Edge mode: select source node":
            return elements, "Tap a node or edge to highlight it", var_code, {"type": "info", "message": "Edge creation cancelled", "time": "3000"}

        for el in elements:
            el.get("data", {}).pop("_edge_order", None)
        return elements, "Edge mode: select source node", var_code, {"type": "info", "message": "Select source node (press to edge button again to cancel edge creation)", "time": "60000"}

    # Handle node taps only if in edge mode
    if trigger == "cytoscape.tapNode" and tapped_node and status and status.startswith("Edge mode"):
        node_id = tapped_node["id"]

        selected = [
            el for el in elements
            if el.get("data", {}).get("_edge_order")
        ]

        # First node (source)
        if len(selected) == 0:
            for el in elements:
                if el.get("data", {}).get("id") == node_id:
                    if "plate" in el.get("data", {}).get("id"):
                        return elements, "Cannot create edges to plates", var_code, {"type": "warning", "message": "Cannot create edges to plates", "time": "5000"}

            for el in elements:
                if el.get("data", {}).get("id") == node_id:
                    el["data"]["_edge_order"] = 1
            return elements, f"Edge mode: source = {id_to_label(elements, node_id)}. Select target node", var_code, {"type": "info", "message": f"Select target node, current selected source node {id_to_label(elements, node_id)}. (press edge button twice to cancel)", "time": "60000"}

        # Second node (target)
        if len(selected) == 1:
            src = selected[0]["data"]["id"]
            tgt = node_id

            # Disallow self-loops
            if src == node_id:
                return elements, "Target must be different from source", var_code, {"type": "warning", "message": "Target node must be different from source node", "time": "5000"}

            # Disallow edges to plates
            for el in elements:
                if el.get("data", {}).get("id") == node_id:
                    if "plate" in el.get("data", {}).get("id"):
                        return elements, "Cannot create edges to plates", var_code, {"type": "warning", "message": "Cannot create edges to plates", "time": "5000"}
                    
            for el in elements:
                data = el.get("data", {})
                if "source" in data and "target" in data:
                    # Same direction
                    if data["source"] == src and data["target"] == tgt:
                        return elements, f"Edge already exists: {id_to_label(elements, src)} → {id_to_label(elements, tgt)}", var_code, {"type": "warning", "message": f"Edge already exists: {id_to_label(elements, src)} → {id_to_label(elements, tgt)}", "time": "5000"}

                    # Opposite direction
                    if data["source"] == tgt and data["target"] == src:
                        return elements, f"Reverse edge exists: {id_to_label(elements, tgt)} → {id_to_label(elements, src)}", var_code, {"type": "warning", "message": f"Reverse edge exists: {id_to_label(elements, tgt)} → {id_to_label(elements, src)}", "time": "5000"}

            # Create edge
            elements.append({"data": {"source": src, "target": node_id, "type": "edge"}})

            # Clear temporary state
            for el in elements:
                el.get("data", {}).pop("_edge_order", None)

            return elements, f"Created edge: {id_to_label(elements, src)} → {id_to_label(elements, node_id)}", var_code, {"type": "success", "message": f"Created edge: {id_to_label(elements, src)} → {id_to_label(elements, node_id)}", "time": "3000"}

    return elements, status, var_code, no_update


@app.callback(
    Output("debug-output", "children"),
    Input("cytoscape", "tapNode"),
    Input("cytoscape", "tapEdge"),
    Input("cytoscape", "tapNodeData"),
    Input("cytoscape", "tapEdgeData"),
    State("cytoscape", "elements"),
)
def show_tapped_element(_, __, node_data, edge_data, elements):
    global last_tap

    ctx = dash.callback_context

    if not ctx.triggered:
        return "Tap a node or edge to highlight it"

    trigger = ctx.triggered[0]["prop_id"]

    # Last tapped item detection
    if trigger == "cytoscape.tapNode":
        last_tap = node_data
    if trigger == "cytoscape.tapEdge":
        last_tap = edge_data

    if trigger == "cytoscape.tapNode" and node_data:
        return f"Tapped node: {node_data['label']}" #{node_data['id']}

    if trigger == "cytoscape.tapEdge" and edge_data:
        src = edge_data["source"]
        tgt = edge_data["target"]
        return f"Tapped edge: {id_to_label(elements, src)} → {id_to_label(elements, tgt)}"

    return "Tap a node or edge to highlight it"


@app.callback(
    Output("download-graph", "data"),
    Input("export-button", "n_clicks"),
    State("cytoscape", "elements"),
    State("user-code", "value"),
    prevent_initial_call=True,
)
def export_graph(n_clicks, elements, user_code):
    #print(elements)
    payload = {
        "elements": elements,
        "user_code": user_code,
    }

    return dict(
        content=json.dumps(payload, indent=2),
        filename="graph.json",
    )

@app.callback(
    Output("plate-selector", "options"),
    Input("cytoscape", "elements"),
)
def update_plate_list(elements):
    plates = get_plates(elements)
    return [
        {
            "label": el["data"].get("label", el["data"]["id"]),
            "value": el["data"]["id"],
        }
        for el in plates
    ]

@app.callback(
    Output("plate-label", "value"),
    Output("plate-sample", "value"),
    Input("plate-selector", "value"),
    State("cytoscape", "elements"),
)
def load_plate_fields(plate_id, elements):
    if not plate_id:
        return "", ""

    for el in elements:
        if el.get("data", {}).get("id") == plate_id:
            return (
                el["data"].get("label", ""),
                el["data"].get("sample", ""),
            )

    return "", ""

@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("plate-status", "children"),
    Output("status-store", "data", allow_duplicate=True),
    Input("create-plate", "n_clicks"),
    Input("update-plate", "n_clicks"),
    Input("delete-plate", "n_clicks"),
    State("plate-selector", "value"),
    State("plate-label", "value"),
    State("plate-sample", "value"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def manage_plates(n_create, n_update, n_delete, plate_id, label, sample, elements):
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"]

    if trigger == "create-plate.n_clicks":
        new_id = f"plate-{uuid.uuid4()}"
        elements.append({
            "data": {
                "id": new_id,
                "label": label or "New Plate",
                "type": "plate",
                "sample": sample or "",
            },
            "classes": "plate",
        })
        return elements, f"Created plate: {label}", {"type": "success", "message": f"Created plate {label}", "time": "4000"}

    if trigger == "update-plate.n_clicks":
        if not plate_id:
            return elements, "No plate selected", {"type": "warning", "message": "No plate selected", "time": "5000"}

        for el in elements:
            if el.get("data", {}).get("id") == plate_id:
                if label is not None:
                    el["data"]["label"] = label
                if sample is not None:
                    el["data"]["sample"] = sample
                return elements, f"Updated plate: {label}", {"type": "success", "message": f"Updated plate: {label}", "time": "4000"}

    if trigger == "delete-plate.n_clicks":
        if not plate_id:
            return elements, "No plate selected", {"type": "warning", "message": "No plate selected", "time": "5000"}

        label = ""
        new_elements = []
        for el in elements:
            data = el.get("data", {})
            if data.get("id") == plate_id:
                label = el["data"]["label"]
                continue
            if data.get("parent") == plate_id:
                data.pop("parent", None)
            new_elements.append(el)

        new_elements = remap_ids(new_elements)

        return new_elements, f"Deleted plate", {"type": "info", "message": f"Deleted plate {label}", "time": "5000"}

    return elements, "", no_update

@app.callback(
    Output("attr-panel", "children"),
    Input("cy-wrapper", "n_clicks"),
    Input("cytoscape", "tapNode"),
    Input("cytoscape", "tapEdge"),
    Input("render-status", "data"),
    Input("cytoscape", "tapNodeData"),
    Input("cytoscape", "tapEdgeData"),
    State("cytoscape", "elements"),
)
def render_attr_panel(_, __, ___, ____, node_data, edge_data, elements):
    global last_tap

    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"]
    #print(trigger, before_last_tap, last_tap)

    #print(last_tap)

    if trigger == "cy-wrapper.n_clicks" or last_tap == None:
        return html.Div("Select a node or edge")

    if node_data and last_tap["type"] != "edge":
        node_type = node_data.get("type", "").split()[0]

        if node_type == "plate":
            return html.Div("Plate selected (no editable attributes)")

        if node_type == "param":
            return [
                html.H5("Hyperparameter"),

                html.Label("Label"),
                dcc.Input(
                    id="param-label",
                    type="text",
                    value=node_data.get("label", ""),
                ),

                html.Br(),

                html.Label("Value"),
                dcc.Input(
                    id="param-value",
                    type="text",
                    value=node_data.get("value", ""),
                ),

                html.Br(),

                html.Button("Delete Parameter", id="delete-var"),
            ]

        if node_type == "var":
            plates = [
                {"label": el["data"]["label"], "value": el["data"]["id"]}
                for el in elements
                if el.get("data", {}).get("type") == "plate"
            ]

            dist = node_data.get("dist", {})
            dist_name = dist.get("name")
            dist_params = dist.get("params", {})

            observed = "observed" in node_data.get("type", "")

            param_inputs = []

            if dist_name in DISTRIBUTIONS:
                param_inputs.append(html.H5("Parameters"))

                incoming_ids = {
                    el["data"]["source"]
                    for el in elements
                    if "source" in el.get("data", {})
                    and el["data"]["target"] == node_data["id"]
                }

                ref_options = [
                    {"label": el["data"]["label"], "value": el["data"]["id"]}
                    for el in elements
                    if el.get("data", {}).get("id") in incoming_ids
                    and el.get("data", {}).get("type", "").startswith(("var", "param"))
                ]

                for p in DISTRIBUTIONS[dist_name]:
                    param_data = dist_params.get(p, {})
                    mode = param_data.get("mode")

                    value_val = param_data.get("value", "") if mode == "value" else ""
                    ref_val = param_data.get("ref") if mode == "ref" else None

                    param_inputs.extend([
                        html.Label(PARAM_LABELS.get(p, p)),

                        html.Div(
                        [
                            dcc.Input(
                                id={"type": "dist-param-value", "name": p},
                                type="text",
                                value=value_val,
                                placeholder="Enter value",
                            ),
                        ]),

                        dcc.Dropdown(
                            id={"type": "dist-param-ref", "name": p},
                            options=ref_options,
                            value=ref_val,
                            clearable=True,
                            placeholder="Select variable/hyperparam",
                            style={"color": "black"}
                        ),

                        html.Br(), 
                    ])

            return [
                html.H5("Variable"),

                html.Label("Label"),
                dcc.Input(
                    id="var-label",
                    type="text",
                    value=node_data.get("label", ""),
                ),

                html.Br(), html.Br(), 

                html.H5("Distribution"),
                

                dcc.Dropdown(
                    id="var-dist",
                    options=[
                        {"label": k, "value": k}
                        for k in DISTRIBUTIONS.keys()
                    ],
                    value=dist_name,
                    clearable=True,
                    style={"color": "black"}
                ),

                html.Br(),

                html.Div(param_inputs, id="param-list"),

                html.H5("Plate"),
                dcc.Dropdown(
                    id="var-plate",
                    options=plates,
                    value=node_data.get("parent"),
                    clearable=True,
                    style={"color": "black"}
                ),

                html.Br(),

                dcc.Checklist(
                    id="var-observed",
                    options=[{"label": "Observed", "value": "observed"}],
                    value=["observed"] if observed else [],
                ),

                html.Br(),

                html.Button("Delete Variable", id="delete-var"),
            ]

    if edge_data:
        return [
            html.H5("Edge"),

            html.Label("Label"),
            html.Div("Directed edge"),

            html.Br(),

            html.Label("Source"),
            html.Div(edge_data["source"]),

            html.Br(),

            html.Label("Destination"),
            html.Div(edge_data["target"]),

            html.Br(),

            html.Button("Delete Edge", id="delete-edge"),
        ]

    return html.Div("Select a node or edge")

@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("attr-status", "children", allow_duplicate=True),
    Input("param-label", "value"),
    Input("param-value", "value"),
    State("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def update_param_attrs(label, value, node_data, elements):
    if not node_data:
        return no_update, no_update

    node_id = node_data["id"]

    for el in elements:
        if el.get("data", {}).get("id") == node_id:
            if label is not None:
                el["data"]["label"] = label
            if value is not None:
                el["data"]["value"] = value

            return elements, f"Updated hyperparameter: {label}"

    return no_update, no_update

@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("attr-status", "children", allow_duplicate=True),
    Output("attr-panel", "children", allow_duplicate=True),
    Input("var-label", "value"),
    Input("var-plate", "value"),
    Input("var-observed", "value"),
    State("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    State("attr-panel", "children"),
    prevent_initial_call=True,
)
def update_var_attrs(label, plate, observed, node_data, elements, div):
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"]

    #print(trigger)

    if not node_data:
        return no_update, no_update, no_update

    node_id = node_data["id"]

    for el in elements:
        if el.get("data", {}).get("id") == node_id:
            el["data"]["label"] = label

            if trigger == "var-plate.value":
                if plate:
                    el["data"]["parent"] = plate
                else:
                    el["data"].pop("parent", None)

                if trigger == "var-plate.value":
                    elements = remap_ids(elements)

                return (
                    elements,
                    f"Moved variable to new plate",
                    html.Div("Select a node or edge"),
                )

            base_type = "var"
            if observed:
                el["data"]["type"] = f"{base_type} observed"
                el["classes"] = "var observed"
            else:
                el["data"]["type"] = base_type
                el["classes"] = "var"

            return elements, f"Updated variable: {label}", no_update

    return no_update, no_update, no_update

@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("attr-status", "children", allow_duplicate=True),
    Output("attr-panel", "children", allow_duplicate=True),
    Input("delete-var", "n_clicks"),
    State("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def delete_variable(n_clicks, node_data, elements):
    ctx = dash.callback_context

    if not ctx.triggered or ctx.triggered[0]["prop_id"] != "delete-var.n_clicks":
        return no_update, no_update, no_update

    if not n_clicks or not node_data:
        return no_update, no_update, no_update

    node_id = node_data["id"]
    label = node_data.get("label", "")

    elements = [
        el for el in elements
        if not (
            el.get("data", {}).get("id") == node_id or
            el.get("data", {}).get("source") == node_id or
            el.get("data", {}).get("target") == node_id
        )
    ]

    return elements, f"Deleted variable: {label}", html.Div("Select a node or edge")


@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("attr-status", "children", allow_duplicate=True),
    Output("attr-panel", "children", allow_duplicate=True),
    Input("delete-edge", "n_clicks"),
    State("cytoscape", "tapEdgeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def delete_edge(n_clicks, edge_data, elements):
    ctx = dash.callback_context

    if not ctx.triggered or ctx.triggered[0]["prop_id"] != "delete-edge.n_clicks":
        return no_update, no_update, no_update

    if not n_clicks or not edge_data:
        return no_update, no_update, no_update

    src = edge_data["source"]
    tgt = edge_data["target"]

    elements = [
        el for el in elements
        if not (
            el.get("data", {}).get("source") == src and
            el.get("data", {}).get("target") == tgt
        )
    ]

    return (
        elements,
        f"Deleted edge: {id_to_label(elements, src)} → {id_to_label(elements, tgt)}",
        html.Div("Select a node or edge"),
    )

@app.callback(
    Output("param-list", "children"),
    Input("var-dist", "value"),
    State("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def render_dist_params(dist_name, node_data, elements):
    if not dist_name or not node_data:
        return []

    params = DISTRIBUTIONS.get(dist_name, [])
    stored = node_data.get("dist", {}).get("params", {})

    node_id = node_data["id"]

    # find incoming edges into node
    incoming_ids = {
        el["data"]["source"]
        for el in elements
        if "source" in el.get("data", {})
        and el["data"]["target"] == node_id
    }

    # list refs of nodes coming into this node
    refs_options = [
        {
            "label": el["data"]["label"],
            "value": el["data"]["id"],
        }
        for el in elements
        if el.get("data", {}).get("id") in incoming_ids
        and el.get("data", {}).get("type", "").startswith(("param", "var"))
        and el["data"]["id"] != node_id 
    ]

    children = [html.H5("Parameters")]

    for p in params:
        param_data = stored.get(p, {})
        mode = param_data.get("mode", "value")

        value_val = param_data.get("value") if mode == "value" else ""
        ref_val = param_data.get("ref") if mode == "ref" else None

        children.extend([
            html.Label(PARAM_LABELS.get(p, p)),

            html.Div(
            [
                dcc.Input(
                    id={"type": "dist-param-value", "name": p},
                    type="text",
                    value=value_val,
                    placeholder="Enter value",
                    debounce=True,
                ),
            ]),

            dcc.Dropdown(
                id={"type": "dist-param-ref", "name": p},
                options=refs_options,
                value=ref_val,
                placeholder="Select variable/hyperparam",
                clearable=True,
                style={"color": "black"}
            ),
            html.Br(),
        ])

    return children


@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("attr-status", "children", allow_duplicate=True),
    Input("var-dist", "value"),
    Input({"type": "dist-param-value", "name": dash.ALL}, "value"),
    Input({"type": "dist-param-ref", "name": dash.ALL}, "value"),
    State({"type": "dist-param-value", "name": dash.ALL}, "id"),
    State("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def update_var_distribution(dist_name, values, refs, ids, node_data, elements):
    if not node_data:
        return no_update, no_update

    node_id = node_data["id"]
    params = {}

    for i, id_ in enumerate(ids):
        name = id_["name"]
        val = values[i] if i < len(values) else None
        ref = refs[i] if i < len(refs) else None

        if val not in (None, ""):
            # If value entered, clear ref
            params[name] = {"mode": "value", "value": val}
        elif ref:
            # If ref selected, clear value
            params[name] = {"mode": "ref", "ref": ref}

    for el in elements:
        if el.get("data", {}).get("id") == node_id:
            if not dist_name:
                el["data"].pop("dist", None)
                return elements, "Cleared distribution"

            el["data"]["dist"] = {"name": dist_name, "params": params}
            return elements, f"Updated distribution: {dist_name}"

    return no_update, no_update

@app.callback(
    Output({"type": "dist-param-value", "name": dash.MATCH}, "value"),
    Output({"type": "dist-param-ref", "name": dash.MATCH}, "value"),
    Input({"type": "dist-param-value", "name": dash.MATCH}, "value"),
    Input({"type": "dist-param-ref", "name": dash.MATCH}, "value"),
    prevent_initial_call=True,
)
def sync_value_and_ref(val, ref):
    ctx = dash.callback_context
    if not ctx.triggered:
        return no_update, no_update

    trigger = ctx.triggered_id

    # Value was typed, clear ref
    if trigger["type"] == "dist-param-value":
        if val not in (None, ""):
            return val, None

    # Ref was selected, clear value
    if trigger["type"] == "dist-param-ref":
        if ref not in (None, ""):
            return None, ref

    return no_update, no_update

@app.callback(
    Output("cytoscape", "zoom"),
    Output("cytoscape", "pan"),
    Input("zoom-in", "n_clicks"),
    Input("zoom-out", "n_clicks"),
    Input("zoom-reset", "n_clicks"),
    State("cytoscape", "zoom"),
    prevent_initial_call=True,
)
def control_zoom(zin, zout, zreset, current_zoom):
    ctx = dash.callback_context
    trigger = ctx.triggered_id

    if current_zoom is None:
        current_zoom = 1.41

    if trigger == "zoom-in":
        return min(current_zoom * 1.2, 20.0), no_update

    if trigger == "zoom-out":
        return max(current_zoom / 1.2, 0.05), no_update

    if trigger == "zoom-reset":
        return 1.41, {"x": 0, "y": 0}

    return no_update, no_update

@app.callback(
    Output("render-status", "data"),
    Input("import-upload", "contents"),
    Input("scan-image-upload", "contents"),
    prevent_initial_call=True,
)
def clear_attr_panel(_, __):
    return 1

@app.callback(
    Output("cytoscape", "elements", allow_duplicate=True),
    Output("render-status", "data", allow_duplicate=True),
    Input("render-button", "n_clicks"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def render_graph(render, elements):
    
    new_elements = remap_ids(elements)

    return new_elements, 2

if __name__ == "__main__":
    app.run(debug=True)
