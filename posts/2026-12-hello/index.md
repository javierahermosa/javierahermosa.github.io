---
title: "Starting from scratch"
date: 2026-12-15
categories: [notes]
description: "What this blog is for, and the first thing I'm building."
draft: true
---

Over the year 2027 I'm going to build neural networks from first principles,
up to training small language models myself, write down what I learn
along the way, and teach it at Elevate Tech.

Each post will be about one concrete thing I built: what I expected, what
actually happened, and the bug that took the longest to find. 

All the code will be on: [GitHub](https://github.com/javierahermosa).

First up: **micrograd**, a tiny autograd engine. 

The core idea fits in one line, the chain rule:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\,\frac{\partial y}{\partial x}
$$

```python
class Value:
    def __init__(self, data, children=()):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
```

<!-- This post is a draft (draft: true above), so it won't appear on the site.
     Delete that line when you're ready to publish. -->
