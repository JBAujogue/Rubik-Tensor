# My ideas

## Existing directions of work based on rubik cubes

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
- Use a pretrained model as state encoder and planner, and finetune it to the problem.
  This approach is largely sub-optimal on the toy model, but is realistic as the base model and approach can be generalized to non-toy models of similar nature,
  where the base capabilities of the pretrained model are mandatory.

## Our direction of interest

We will use a pretrained LLM as state encoder and planner.
It will be trained on several tasks:

- State reconstruction: given a state being partially masked, unmask the missing parts.
- Action sequence reconstruction: given a source state, a target state, and a sequence of actions being partially masked, unmask the missing actions.
- Target state generation: given a source state and a sequence of actions, predict the target state.
- Source state generation: given a target state and a sequence of actions, predict the source state.
- Action sequence generation: given a source state, a target state, generate the full sequence of actions.

