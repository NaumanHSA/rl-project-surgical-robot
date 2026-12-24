"""The methods we tried on NeedlePick that did not make the final method.

We have used these methods in the NeedlePick notebook and they plug into the core code in surgrl/ without changing it:

    agents.py    QFilterAgent and TD3BCAgent: other actor losses for learning from the expert's demonstrations
    clock.py     ClockObs: the elapsed time t/T added to the observation
    train.py     python -m surgrl.experiments.train: surgrl.train plus --qfilter, --td3bc, --clock and --lr-decay
    evaluate.py  python -m surgrl.experiments.evaluate: surgrl.evaluate, able to load runs trained with the clock

The residual policy itself is in the core code (surgrl/agent.py), since it is part of the final method.
"""
