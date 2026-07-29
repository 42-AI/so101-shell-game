from langchain_core.tools import tool


@tool
def pick_and_place(obj_id: str, des: str) -> str:
    """Pick up a detected object and place it at a destination.

    Args:
        object_id: id of the detected object to pick up (e.g. "object_2")
        destination: where to place it (e.g. "the box", "the left tray")
    """
    print(f"[robot] pick_and_place(object_id={obj_id!r}, destination={des!r})")
    return f"Picked up {obj_id} and placed it at {des}."
