from langchain_core.tools import tool

@tool
def pick_and_place(object_id: str, destination: str) -> str:
    """Pick up a detected object and place it at a destination.

    Args:
        object_id: id of the detected object to pick up (e.g. "object_2")
        destination: where to place it (e.g. "the box", "the left tray")
    """
    print(f"[robot] pick_and_place(object_id={object_id!r}, destination={destination!r})")
    return f"Picked up {object_id} and placed it at {destination}."
