# This project

## Purpose of this work

### Existing directions of work based on rubik cubes

Rubik cubes is a toy model for many experimentations.
This toy model has the following particularities:

- The set of possible states of the environment (e.g. the cube) is finite.
- The actor operate on a state at discrete time intervals.
- The actions performed by the actor are the only ones modifying a state, there are no external events.
- The result of a sequence of actions is computable.
- The equality between 2 states is verifiable.

In this toy model, the baseline purpose is to design a model that starts from any state and find the shortest sequence of actions in oder to reach a predefined sloved state.
This must be confronted to real-world environements where only a subset, or perhaps none of the above particularities are fulfilled, and where common sense or external knowledge is necessary to reason over states.
Thus, when considering this toy model, can the try to:

- Use a task-specific state encoder and planner to solve the problem.
  The resulting models know nothing more than solving the task at hand, which is unrealistic in real-world models where common sense is mandatory.
  References are:
  - [Cubegpt](https://github.com/stanleytheli/cubegpt-4/tree/main) - Transformer-based, comparing custom architectures trained from scratch.
  - [CayleyPy](https://github.com/cayleypy/cayleypy/tree/main) and [CayleyPy-cube](https://github.com/khoruzhii/cayleypy-cube/tree/main), basic MLP with a focus on the environment symmetries.
  - [EfficientCube](https://github.com/kyo-takano/efficientcube/tree/main), basic MLP with a focus on data generation and the training protocol.
  - [RubiksCube-OptimalSolver](https://github.com/hkociemba/RubiksCube-OptimalSolver/tree/master) and [RubiksCube-TwophaseSolver](https://github.com/hkociemba/RubiksCube-TwophaseSolver/tree/master) are non-AI solvers.
- Use a pretrained model as state encoder and planner, and finetune it to the problem.
  This approach is largely sub-optimal on the toy model, but is realistic as the base model and approach can be generalized to non-toy models of similar nature,
  where the base capabilities of the pretrained model are mandatory.

### Our direction of interest

We will use a pretrained LLM as state encoder and planner.
It will be trained on several tasks:

- State reconstruction: given a state being partially masked, unmask the missing parts.
- Action sequence reconstruction: given a source state, a target state, and a sequence of actions being partially masked, unmask the missing actions.
- Target state generation: given a source state and a sequence of actions, predict the target state.
- Source state generation: given a target state and a sequence of actions, predict the source state.
- Action sequence generation: given a source state, a target state, generate the full sequence of actions.

### Outcome of the work

We want to set a _training protocol_ leveraging a given pretrained model, that solves this toy model while also generalizing to more challenging, less secure real-world environments.

## Model, data and training

### Model

The pretrained model is a purely text-based LLM.
To make this model able to read states and actions, and able to generate new states and actions, we set a code-to-test API on top of a rubik-cube engine.
The engine defines states, actions and does the action execution (e.g. converting a given state to a new state).

Each state is converted to a block of text through a rule-based conversion, carrying a short description of the state-independent environment
(e.g. the cube dimension, as well as a short explanation of the state-to-text logic itself), followed by the state itself:
For that we describe each face consecutively, each face being described as a n x n grid of colors.
Each elementary action is indexed by coordinates (axis, slice, orientation), which are mapped naturally into a single textual description.
We also provide the description of an elementary action as a full permutation of the 6 n x n color grids.
This latter allows to describe composed elementary actions as permutations as well (for such composed actions, no single coordinate description exists).

The model is expected to generate states and actions that match the above description, e.g. they must match the textual description that would have been generated from the states/actions as if they came from the cube engine.




