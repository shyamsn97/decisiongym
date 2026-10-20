package decisionworld.bridge;

import engine.core.MarioEvent;
import engine.core.MarioForwardModel;
import engine.core.MarioRender;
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
import javax.imageio.ImageIO;

public final class LiveFrameMarioBatch {
    private static final int WIDTH = 256;
    private static final int HEIGHT = 240;

    private MarioWorld[] worlds;
    private MarioRender[] renderers;

    public void initialize(
            String level,
            int timer,
            String imageDirectory,
            int count) {
        if (count < 1) {
            throw new IllegalArgumentException("count must be positive");
        }
        GraphicsConfiguration configuration =
                new BufferedGraphicsConfiguration();
        Assets.init(configuration, imageDirectory);
        this.worlds = new MarioWorld[count];
        this.renderers = new MarioRender[count];
        for (int index = 0; index < count; index++) {
            MarioWorld world = new MarioWorld(new MarioEvent[0], 1);
            world.visuals = true;
            world.initializeLevel(level, timer * 1000);
            world.initializeVisuals(configuration);
            world.mario.isLarge = true;
            world.update(new boolean[MarioActions.numberOfActions()]);
            this.worlds[index] = world;
            this.renderers[index] = new MarioRender(1.0f);
        }
    }

    public byte[][] renderFrames(int[] indices) throws Exception {
        requireInitialized();
        byte[][] frames = new byte[indices.length][];
        for (int output = 0; output < indices.length; output++) {
            int index = indices[output];
            frames[output] = render(this.renderers[index], this.worlds[index]);
        }
        return frames;
    }

    public void step(boolean[][] actions) {
        requireInitialized();
        if (actions.length != this.worlds.length) {
            throw new IllegalArgumentException(
                    "actions must match the batch size");
        }
        for (int index = 0; index < this.worlds.length; index++) {
            if (isRunning(index)) {
                this.worlds[index].update(actions[index]);
            }
        }
    }

    public boolean isRunning(int index) {
        requireInitialized();
        return this.worlds[index].gameStatus == GameStatus.RUNNING;
    }

    public double completion(int index) {
        requireInitialized();
        return new MarioForwardModel(
                this.worlds[index].clone()).getCompletionPercentage();
    }

    public String status(int index) {
        requireInitialized();
        return this.worlds[index].gameStatus.toString();
    }

    private void requireInitialized() {
        if (this.worlds == null) {
            throw new IllegalStateException("batch is not initialized");
        }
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
        private final GraphicsDevice device =
                new BufferedGraphicsDevice(this);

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
            return "decisionworld-live-frame-batch";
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
