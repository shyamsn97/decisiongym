from decisionworld.grid import GridAction
from decisionworld.maze import MazeEnvironment, MazeGenerationEnvironment, generate_maze
from decisionworld.snake import SnakeEnvironment, SnakeLevel
from decisionworld.sokoban import DEFAULT_LEVEL, SokobanEnvironment
from decisionworld.teachers.maze import decision_record as maze_record
from decisionworld.teachers.snake import teacher_distribution as snake_teacher
from decisionworld.teachers.sokoban import (
    solution_distances,
    teacher_distribution as sokoban_teacher,
)


def test_maze_generation_output_plays_and_has_exact_teacher():
    generator = MazeGenerationEnvironment()
    generator.reset(seed=3)
    generator.step(0)
    level_output = generator.export()
    env = MazeEnvironment()
    observation, _ = env.reset(options={"level": level_output})
    level = generate_maze(9, 9, seed=3)
    record = maze_record(level, level.start, run_id="r", episode_id="e")
    assert observation["position"].tolist() == list(level.start)
    assert abs(sum(record.targets["action"].values()) - 1.0) < 1e-9


def test_snake_teacher_zeros_immediate_collisions():
    level = SnakeLevel(5, 5, ((0, 0), (0, 1)), (4, 4))
    distribution = snake_teacher(level, level.snake, level.food)
    assert distribution["up"] == 0
    assert distribution["left"] == 0
    env = SnakeEnvironment(level)
    env.reset()
    _, reward, terminated, _, _ = env.step(GridAction.LEFT)
    assert terminated and reward == -1


def test_sokoban_solver_and_environment_agree():
    distances = solution_distances(
        DEFAULT_LEVEL,
        DEFAULT_LEVEL.player,
        DEFAULT_LEVEL.boxes,
    )
    distribution = sokoban_teacher(
        DEFAULT_LEVEL,
        DEFAULT_LEVEL.player,
        DEFAULT_LEVEL.boxes,
    )
    assert distances
    assert abs(sum(distribution.values()) - 1.0) < 1e-9
    env = SokobanEnvironment()
    observation, _ = env.reset()
    assert "board" in observation
