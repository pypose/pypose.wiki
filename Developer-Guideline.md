1. Indentation: **4 spaces**.
2. Maximum line length, i.e., **90 characters**. 
   
   If you use VS Code, it has a vertical ruler showing the line limits in its editor (configured by [`.vscode/settings.json`](https://github.com/pypose/pypose/blob/main/.vscode/settings.json)).
3. There are spaces between operators, e.g., `a + b` instead of `a+b`.
4. There are two space **lines between classes/functions** and **one space line between class methods**.
5. Don’t include **commented unused code segments** or lines. 
6. In documentation: provide links to slides, papers, or reports for your implementation.
   
   Specify their pages and equation numbers. Make it as straightforward as possible.

   An example from the [IMU module](https://pypose.org/docs/main/generated/pypose.module.IMUPreintegrator/#pypose.module.IMUPreintegrator) is to add a proper note (see source codes for how to use docstring):

   [<img width="713" alt="image" src="https://user-images.githubusercontent.com/8695500/233859146-8340d96d-f2c5-44f8-91f4-24c9935320ac.png">](https://pypose.org/docs/main/generated/pypose.module.IMUPreintegrator/#pypose.module.IMUPreintegrator)

7. Class and variable Naming Convention:
   - As less `_` as possible.
   - Use abbreviations if possible, e.g., MPC, EKF, KF, LM.
   - Follow PyTorch’s name convention, e.g., linalg.
     - An example: https://pytorch.org/docs/stable/linalg.html
   - Function: lowercase
   - Class: Capitalizing the class’s first character. If abbr, capitalize all characters.

8. Try your best to **avoid loops**, but if you have to implement a loop.

   Avoid creating many small Tensors, as PyTorch has a big overhead for every Tensor.

   Bad way:
   ```python
   states = []
   for t in range(T):
       state = torch.Tensor(...)
       states.append(state)
   states = torch.cat(states)
   ```

   Good way:
   ```python
   states = torch.zeros(T, N)
   for t in range(T):
       state[t] = .. 
   ```
9. Remember to add benchmark/unit tests.

10. Always implement batch operations, e.g., via `[...., i]` and indexing with **negative numbers**.
    
    In this way, your implementation will work for any batched data including multiple batch dimensions, e.g., `[B1, B2, B3, N]`.

    Here is an example for a bicycle model:
    
    **Wrong** way:
    ```python
    theta = state[2] + input[1]
    x = state[0] + input[0] * theta.cos()
    y = state[1] + input[0] * theta.sin()
    state_new = torch.stack([x, y, theta], dim=0)
    ```
    A **better** way (**not recommended**):
    ```python
    theta = state[:, 2] + input[:, 1]
    x = state[:, 0] + input[:, 0] * theta.cos()
    y = state[:, 1] + input[:, 0] * theta.sin()
    state_new =  torch.stack([x, y, theta], dim=1)
    ```
    **Recommended** way:
    ```python
    theta = state[..., 2] + input[..., 1]
    x = state[..., 0] + input[..., 0] * theta.cos()
    y = state[..., 1] + input[..., 0] * theta.sin()
    state_new =  torch.stack([x, y, theta], dim=-1)
    ```
    **Note**: we index via negative number, i.e., `dim=-1` instead of `dim=1`.

11. **Important**: some [indexing methods you need to know](https://pytorch.org/cppdocs/notes/tensor_indexing.html#translating-between-python-c-index-types)

12. Use **pyramid** importing style:
    
    Good way
    ```python
    import os, torch
    import pypose as pp
    from torch import nn
    from pgo_dataset import G2OPGO
    import matplotlib.pyplot as plt
    import pypose.optim.solver as ppos
    import pypose.optim.kernel as ppok
    import pypose.optim.strategy as post
    from pypose.optim.scheduler import StopOnPlateau
    ```
    Bad way
    ```python
    from torch import nn
    import torch
    import torch.optim as optim
    from pypose.optim.scheduler import StopOnPlateau
    import os
    import pickle as pkl
    import argparse
    import matplotlib.pyplot as plt

    ```
    [PyPose code example](https://github.com/pypose/pypose/blob/f7fb8fe451c92c087ef2745aeccca6b0103c1e31/examples/module/pgo/pgo.py#L1)

14. PyPose is a math-heavy package, remember to use proper multiplication operations to avoid confusion.

    **Avoid** using multiple `view` and `reshape` to achieve the target multiplication.

    Here is a list of useful multiplication operations.

| Function                   | Description                                   | Example                                                                                                                        |
|----------------------------|-----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `torch.bmm`                  | Batched matrix-matrix product               | m1 = torch.randn(3, 2, 4)<br> m2 = torch.randn(3, 4, 3)<br> out = m1.bmm(m2)<br> out.shape<br> Output: torch.Size([3, 2, 3]) |
| `torch.matmul` (`@`)          | Broadcastable matrix-matrix product           | m1 = torch.randn(5, 4, 2, 4)<br> m2 = torch.randn(4, 4, 3)<br> out = m1 @ m2<br> out.shape<br> Output: torch.Size([5, 4, 2, 3]) |
| `torch.mul` (`*`)             | Multiply elements at corresponding positions  | m1 = torch.randn(4, 2, 4)<br> m2 = torch.randn(4, 2, 4)<br> out = m1 * m2<br> out.shape<br> Output: torch.Size([4, 2, 4]) |
| `pypose.bmv`                | Batched matrix-vector product                 | matrix = torch.randn(2, 1, 3, 2)<br> vec = torch.randn(1, 2, 2)<br> out = pp.bmv(matrix, vec)<br> out.shape<br> Output: torch.Size([2, 2, 3]) |
| `pypose.bvmv`               | Batched vector-matrix-vector product          | v1 = torch.randn(1, 2, 4)<br> mat = torch.randn(2, 2, 4, 5)<br> v2 = torch.randn(2, 1, 5)<br> out = pp.bvmv(v1, mat, v2)<br> out.shape<br> Output: torch.Size([2, 2]) |
| `pypose.cumops`             | Cumulative user-defined operation             | matrix = torch.randn(2, 2, 2)<br> pp.cumops(matrix, 0, lambda a, b : a @ b)|
| `pypose.bvv`                | Batched vector-vector product, results in matrices | - |
| `torch.linalg.multi_dot`    | Efficiently multiplies two or more matrices by reordering the multiplications | - |
| `torch.linalg.vecdot`       | Batch inner product                           | - |
| `torch.cross`               | Cross product                                 | - |
| `torch.inner`               | Inner product                                 | - |

14. Don’t import `pypose` in pypose modules, only import `pypose` in **tests** and **examples**.

15. If a function inside a class definition is not designed to expose to users, then make the function private by adding a `_` as the first character of the function name.

    Alternatively, **don’t add comments via block comment** (`'''`), use line comment (`#`) instead, since block comments will be shown in the documentation.

    ```python
    # This class method is not designed to expose to users.
    @staticmethod
    def svd_control(points):
        # Select 4 control points with SVD
        center = points.mean(dim=-2, keepdim=True)
        translated = points - center
        u, s, vh = torch.linalg.svd(translated.mT @ translated)
        controls = center + s.sqrt().unsqueeze(-1) * vh
        return torch.cat ([center, controls], dim=-2)
    ```

16. Don’t add unnecessary comments if **function and variable names are self-explained**.

    The following two segments have the same functions:

    A **bad** way:
    ```python
    batch_shape = m.shape[: -2]
    # find null space of M
    eigenvalues, eigenvectors = torch.linalg.eig(torch. matmul(m.mT, m))
    # take the real part
    eigenvalues = eigenvalues.real
    eigenvectors = eigenvectors.real
    #sort by eigenvalues (ascending)
    eig_indices = eigenvalues.argsort()
    # take the first 4 eigenvectors, shape(batch_size, 12, 4)
    kernel_bases = torch.gather(eigenvectors, -1, 
                                eig_indices[..., :top].unsqueeze(-2).tile((1,) * len(batch_shape) + (12, 1)))
    return kernel_ bases
    ```
    A **good** way:
    ```python
    batch = M.shape[:-2]
    eigenvalues, eigenvectors = torch.linalg.eig(M.mT @ M)
    eigenvalues, eigenvectors = eigenvalues.real, eigenvectors.real
    index = eigenvalues.argsort(descending=False)[..., :top]      # (..., 4)
    index = index.unsqueeze(-2).tile((1,) * len(batch) + (12, 1)) # (..., 12, 4)
    return torch.gather(eigenvectors, dim=-1, index=index)        # (..., 12, 4)
    ```

17. If you are not familiar with git command lines, you can use VSCode GUI to manage git staging area.

    In the VSCode version control panel, clicking the plus sign will stage a file change.

    Afterward, type in the commit message and click the blue commit button.

    We also suggest learning Git and GitHub in [this tutorial](https://www.udacity.com/course/version-control-with-git--ud123).