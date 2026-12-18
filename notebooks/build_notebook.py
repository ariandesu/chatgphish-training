import sys
import importlib.util
from pathlib import Path

import nbformat
from nbclient import NotebookClient

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

def load_cells(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, repo_root / "notebooks" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cells()

cells_a = load_cells("nb_cells_a", "nb_cells_a.py")
cells_b = load_cells("nb_cells_b", "nb_cells_b.py")

all_cells = cells_a + cells_b

nb = nbformat.v4.new_notebook(cells=all_cells)
nb.metadata.kernelspec = {
    "name": "chatgphish",
    "display_name": "Python (chatgphish)",
    "language": "python",
}

client = NotebookClient(
    nb,
    timeout=1800,
    kernel_name="chatgphish",
    allow_errors=True,
    resources={"metadata": {"path": str(repo_root)}},
)
client.execute()

output_path = repo_root / "notebooks" / "ChatGPhish_FusionNN_training.ipynb"
nbformat.write(nb, output_path)

error_count = sum(
    1 for cell in nb.cells
    if cell.cell_type == "code" and any(
        out.output_type == "error" for out in cell.outputs
    )
)
print(f"Total cells: {len(nb.cells)}")
print(f"Cells with errors: {error_count}")

if error_count > 0:
    error_indices = [
        i for i, cell in enumerate(nb.cells)
        if cell.cell_type == "code" and any(
            out.output_type == "error" for out in cell.outputs
        )
    ]
    print(f"Error cell indices: {error_indices}")
    sys.exit(1)