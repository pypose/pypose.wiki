# Welcome to the PyPose Developers' guideline

1. Indentation: 4 spaces.
2. Maximum line length, i.e., **90 characters**. 
3. There are spaces between operators, e.g., `a + b` instead of `a+b`.
4. There are two space **lines between classes/functions** and **one space line between class methods**.
5. Don’t include **commented unused code segments** or lines. 
6. Documentation: provide links to slides, papers, or reports for your implementation.
   
   Specify their pages and equation numbers. Make it as straightforward as possible.
    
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