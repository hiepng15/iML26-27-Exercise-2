# How does model fit change feature explanations?

![Concrete Strength decision trees at three fit levels with centered ICE, PDP, and ALE](./docs/figures/concrete_strength_tree.png)

For iML Exercise 2, I wanted to see what happens to a feature explanation when the model is too simple, fits well, or starts fitting the training data too closely. I compared decision trees and neural networks on two datasets.

## What I trained

- **Decision trees.** I tried depths **1, 3, 6, and unrestricted**, keeping the other settings fixed.
- **Neural networks.** I trained a separate feedforward MLP for each dataset. I scaled the inputs and target using the training data and converted predictions back to MPa or MPG. The L-BFGS optimizer had a 600-iteration limit.

```mermaid
flowchart LR
    Inputs["Input features<br/>8 for Concrete · 9 for Auto MPG"]
    Hidden1["Hidden layer 1<br/>64 neurons · tanh"]
    Hidden2["Hidden layer 2<br/>64 neurons · tanh"]
    Output["Output layer<br/>1 linear neuron"]
    Inputs --> Hidden1 --> Hidden2 --> Output
```

For each dataset, I kept the architecture fixed and varied the L2 penalty `alpha` (`1000`, `10`, `1`, and `0.01`). A higher penalty puts more pressure on the weights to stay small.

I used the same five validation splits for both families and picked the model with the highest mean validation R² in each family as the good fit. A model with lower training and validation scores is an underfit candidate. A more flexible model that scores higher on training and lower on validation is an overfit candidate. I refit the selected models on the full development set and used a separate test set for the final scores and explanations.

## How to read the figures

Each image shows **underfit, good fit, and overfit** from left to right for one dataset and one model family. The curves show changes in the model’s **predictions** and share a zero at the chosen reference value.

- **Gray, centered ICE (c-ICE).** Each line follows one mix or car. I subtracted its prediction at the reference value to show how much the prediction changes.
- **Blue, centered PDP.** This averages the centered ICE curves across all test rows, including the rows whose gray curves aren’t shown.
- **Orange, ALE.** I grouped nearby feature values into quantile bins. For rows in each bin, I compared predictions at its upper and lower edges, then averaged and accumulated those local changes. I shifted the curve to zero at the same reference as the other curves.

## Concrete Strength

I predicted compressive strength in MPa and looked at **curing age**, with 28 days as the reference. I kept samples from the same mix together when splitting the data. The decision-tree result is at the top. [UCI dataset](https://archive.ics.uci.edu/dataset/165/concrete)

![Concrete Strength neural networks at three fit levels with centered ICE, PDP, and ALE](./docs/figures/concrete_strength_mlp.png)

Depth **6** gave the best average validation R² for the tree. The better-fitting tree and MLP both predicted a sharp rise in strength early in curing. For the MLP with `alpha=1`, ALE kept rising at later ages while the PDP leveled off sooner. That difference is easiest to see at ages with fewer observations.

## Auto MPG

I predicted city fuel economy and examined **vehicle weight**, using the median weight in the development set as the reference. [UCI dataset](https://archive.ics.uci.edu/dataset/9/auto-mpg)

![Auto MPG decision trees at three fit levels with centered ICE, PDP, and ALE](./docs/figures/auto_mpg_tree.png)

![Auto MPG neural networks at three fit levels with centered ICE, PDP, and ALE](./docs/figures/auto_mpg_mlp.png)

Depth **3** led on validation for the tree. The depth-1 tree gave a flat weight effect, while the better-fitting MLP predicted lower MPG as weight increased. With weaker regularization, the MLP had more varied individual effects, and ALE and PDP separated more at the high end of the weight range.

Both datasets gave the same three MLP settings. `alpha=1000` produced nearly constant predictions, `alpha=1` gave the best validation scores, and `alpha=0.01` fit the training data more closely while losing validation and test performance. Some fits reached the iteration limit. The tree results were less clear because both unrestricted trees lost a little validation performance and did better on the final test split.

## AI statement

Vibe coding with my own ideas beats just prompting. The vibes still had to pass `pytest`.
