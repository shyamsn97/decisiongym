package decisionworld.bridge;

import engine.core.MarioAgentEvent;
import engine.core.MarioEvent;
import engine.core.MarioForwardModel;
import engine.core.MarioRender;
import engine.core.MarioResult;
import engine.core.MarioTimer;
import engine.core.MarioWorld;
import engine.helper.Assets;
import engine.helper.GameStatus;
import engine.helper.MarioActions;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.GraphicsDevice;
import java.awt.Rectangle;
import java.awt.Transparency;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import javax.imageio.ImageIO;

public final class LiveFrameMarioGame {
    private static final int WIDTH = 256;
    private static final int HEIGHT = 240;

    public MarioResult play(
            LiveFrameAgent agent,
            String level,
            int timer,
            String imageDirectory) throws Exception {
        GraphicsConfiguration configuration =
                new BufferedGraphicsConfiguration();
        Assets.init(configuration, imageDirectory);

        MarioWorld world = new MarioWorld(new MarioEvent[0], 1);
        world.visuals = true;
        world.initializeLevel(level, timer * 1000);
        world.initializeVisuals(configuration);
        world.mario.isLarge = true;
        world.update(new boolean[MarioActions.numberOfActions()]);

        MarioRender renderer = new MarioRender(1.0f);
        MarioTimer agentTimer = new MarioTimer(40);
        agent.initialize(new MarioForwardModel(world.clone()), agentTimer);

        ArrayList<MarioEvent> gameEvents = new ArrayList<>();
        ArrayList<MarioAgentEvent> agentEvents = new ArrayList<>();
        while (world.gameStatus == GameStatus.RUNNING) {
            MarioForwardModel model = new MarioForwardModel(world.clone());
            boolean[] actions = agent.getActions(
                    model,
                    new MarioTimer(40),
                    render(renderer, world));
            world.update(actions);
            gameEvents.addAll(world.lastFrameEvents);
            agentEvents.add(new MarioAgentEvent(
                    actions,
                    world.mario.x,
                    world.mario.y,
                    (world.mario.isLarge ? 1 : 0)
                            + (world.mario.isFire ? 1 : 0),
                    world.mario.onGround,
                    world.currentTick));
        }
        return new MarioResult(world, gameEvents, agentEvents);
    }

    private static byte[] render(
            MarioRender renderer,
            MarioWorld world) throws Exception {
        BufferedImage nativeFrame = new BufferedImage(
                WIDTH,
                HEIGHT,
                BufferedImage.TYPE_INT_ARGB);
        BufferedImage output = new BufferedImage(
                WIDTH,
                HEIGHT,
                BufferedImage.TYPE_INT_RGB);
        Graphics2D nativeGraphics = nativeFrame.createGraphics();
        Graphics2D outputGraphics = output.createGraphics();
        try {
            renderer.renderWorld(
                    world,
                    nativeFrame,
                    outputGraphics,
                    nativeGraphics);
        } finally {
            nativeGraphics.dispose();
            outputGraphics.dispose();
        }
        ByteArrayOutputStream encoded = new ByteArrayOutputStream();
        ImageIO.write(output, "png", encoded);
        return encoded.toByteArray();
    }

    private static final class BufferedGraphicsConfiguration
            extends GraphicsConfiguration {
        private final GraphicsDevice device = new BufferedGraphicsDevice(this);

        @Override
        public GraphicsDevice getDevice() {
            return this.device;
        }

        @Override
        public ColorModel getColorModel() {
            return ColorModel.getRGBdefault();
        }

        @Override
        public ColorModel getColorModel(int transparency) {
            if (transparency == Transparency.OPAQUE) {
                return new BufferedImage(
                        1,
                        1,
                        BufferedImage.TYPE_INT_RGB).getColorModel();
            }
            return ColorModel.getRGBdefault();
        }

        @Override
        public AffineTransform getDefaultTransform() {
            return new AffineTransform();
        }

        @Override
        public AffineTransform getNormalizingTransform() {
            return new AffineTransform();
        }

        @Override
        public Rectangle getBounds() {
            return new Rectangle(0, 0, WIDTH, HEIGHT);
        }

        @Override
        public BufferedImage createCompatibleImage(
                int width,
                int height,
                int transparency) {
            int imageType = transparency == Transparency.OPAQUE
                    ? BufferedImage.TYPE_INT_RGB
                    : BufferedImage.TYPE_INT_ARGB;
            return new BufferedImage(width, height, imageType);
        }
    }

    private static final class BufferedGraphicsDevice extends GraphicsDevice {
        private final GraphicsConfiguration configuration;

        private BufferedGraphicsDevice(
                GraphicsConfiguration configuration) {
            this.configuration = configuration;
        }

        @Override
        public int getType() {
            return TYPE_RASTER_SCREEN;
        }

        @Override
        public String getIDstring() {
            return "decisionworld-live-frame";
        }

        @Override
        public GraphicsConfiguration[] getConfigurations() {
            return new GraphicsConfiguration[] {this.configuration};
        }

        @Override
        public GraphicsConfiguration getDefaultConfiguration() {
            return this.configuration;
        }
    }
}
