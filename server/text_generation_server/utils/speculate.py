SPECULATE = None
SPECULATE_METHOD = None


def get_speculate() -> int:
    global SPECULATE
    return SPECULATE


def set_speculate(speculate: int):
    global SPECULATE
    SPECULATE = speculate

def get_speculate_method() -> str:
    global SPECULATE_METHOD
    return SPECULATE_METHOD

def set_speculate_method(speculate_method: str):
    global SPECULATE_METHOD
    SPECULATE_METHOD = speculate_method