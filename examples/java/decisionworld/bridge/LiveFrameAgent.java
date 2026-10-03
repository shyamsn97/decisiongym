package decisionworld.bridge;

import engine.core.MarioForwardModel;
import engine.core.MarioTimer;

public interface LiveFrameAgent {
    void initialize(MarioForwardModel model, MarioTimer timer);

    boolean[] getActions(
            MarioForwardModel model,
            MarioTimer timer,
            byte[] pngFrame);

    String getAgentName();
}
