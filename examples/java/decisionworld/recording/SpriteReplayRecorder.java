package decisionworld.recording;

import engine.core.MarioEvent;
import engine.core.MarioRender;
import engine.core.MarioWorld;
import engine.helper.Assets;
import engine.helper.GameStatus;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.GraphicsDevice;
import java.awt.Rectangle;
import java.awt.Transparency;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

public final class SpriteReplayRecorder {
    public static void main(String[] args) throws Exception {
        if (args.length != 6) {
            throw new IllegalArgumentException(
                    "Expected: level actions images frames timer captureEvery");
        }
        String level = Files.readString(
                Path.of(args[0]),
                StandardCharsets.UTF_8);
        List<String> actions = Files.readAllLines(
                Path.of(args[1]),
                StandardCharsets.UTF_8);
        Path frameDirectory = Path.of(args[3]);
        Files.createDirectories(frameDirectory);
        int timer = Integer.parseInt(args[4]);
        int captureEvery = Integer.parseInt(args[5]);

        GraphicsConfiguration configuration =
                new BufferedGraphicsConfiguration();
        Assets.init(configuration, args[2]);
        MarioWorld world = new MarioWorld(new MarioEvent[0], 1);
        world.visuals = true;
        world.initializeLevel(level, timer * 1000);
        world.initializeVisuals(configuration);
        world.update(new boolean[5]);

        MarioRender renderer = new MarioRender(2.0f);
        int frameCount = 0;
        for (int tick = 0; tick < actions.size(); tick++) {
            world.update(decodeActions(actions.get(tick)));
            if (tick % captureEvery == 0) {
                Path output = frameDirectory.resolve(
                        String.format("frame-%06d.png", frameCount));
                renderFrame(renderer, world, output);
                frameCount += 1;
            }
            if (world.gameStatus != GameStatus.RUNNING) {
                break;
            }
        }
    }

    private static boolean[] decodeActions(String encoded) {
        boolean[] result = new boolean[5];
        for (int index = 0; index < result.length; index++) {
            result[index] = encoded.charAt(index) == '1';
        }
        return result;
    }

    private static void renderFrame(
            MarioRender renderer,
            MarioWorld world,
            Path output) throws Exception {
        BufferedImage nativeFrame = new BufferedImage(
                256,
                240,
                BufferedImage.TYPE_INT_ARGB);
        BufferedImage scaledFrame = new BufferedImage(
                512,
                480,
                BufferedImage.TYPE_INT_ARGB);
        Graphics2D nativeGraphics = nativeFrame.createGraphics();
        Graphics2D scaledGraphics = scaledFrame.createGraphics();
        try {
            renderer.renderWorld(
                    world,
                    nativeFrame,
                    scaledGraphics,
                    nativeGraphics);
        } finally {
            nativeGraphics.dispose();
            scaledGraphics.dispose();
        }
        ImageIO.write(scaledFrame, "png", output.toFile());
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
            return new Rectangle(0, 0, 256, 240);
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
            return "decisionworld-offscreen";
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
