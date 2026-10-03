package decisionworld.bridge;

import engine.core.MarioAgent;
import engine.core.MarioForwardModel;
import engine.core.MarioTimer;

public final class DelegatingAgent extends agents.robinBaumgarten.Agent {
    private final MarioAgent delegate;

    public DelegatingAgent(MarioAgent delegate) {
        this.delegate = delegate;
    }

    @Override
    public void initialize(MarioForwardModel model, MarioTimer timer) {
        this.delegate.initialize(model, timer);
    }

    @Override
    public boolean[] getActions(MarioForwardModel model, MarioTimer timer) {
        return this.delegate.getActions(model, timer);
    }

    @Override
    public String getAgentName() {
        return this.delegate.getAgentName();
    }
}
