"""Hand-written completion prompts (base models, no chat template), four per category."""

PROMPTS = {
    "code": [
        'def binary_search(items, target):\n    """Return the index of target in a sorted list, or -1."""\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n',
        "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n        self.items.append(item)\n\n    def pop(self):\n",
        "import numpy as np\n\ndef softmax(x, axis=-1):\n    x = x - np.max(x, axis=axis, keepdims=True)\n",
        "#include <stdio.h>\n\nint factorial(int n) {\n",
    ],
    "prose": [
        "The lighthouse keeper had not spoken to anyone in eleven days when the boat appeared. At first",
        "Sleep is one of the least understood parts of daily life. Researchers have found that",
        "When the city decided to close the old market, the people who worked there",
        "The most important lesson I took from learning to cook is that",
    ],
    "repetitive": [
        "Inventory list:\n- item: steel bolt, size: M4, stock: 120, shelf: A1\n- item: steel bolt, size: M5, stock: 80, shelf: A2\n- item: steel bolt, size: M6, stock: 45, shelf: A3\n- item: steel bolt, size: M8, stock:",
        'The committee approved the revised safety procedure for the north laboratory on Tuesday morning.\n\nThe minutes record the decision word for word: "The committee approved',
        'Original:\n{"sensor": "imu_left", "rate_hz": 200, "frame": "base_link", "enabled": true}\n\nExact copy of the original:\n{"sensor":',
        "for i in range(10):\n    print('row', i)\nfor j in range(10):\n    print('row', j)\nfor k in range(10):\n",
    ],
}
