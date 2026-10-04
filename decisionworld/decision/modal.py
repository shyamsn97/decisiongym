from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Optional, Tuple

from decisionworld.decision.sglang import SGLangDeployment


@dataclass(frozen=True)
class ModalSGLangDeployment:
    """Build a deployable Modal app around DecisionWorld's SGLang server."""

    model: str
    app_name: str = "decisionworld-sglang"
    served_model_name: Optional[str] = None
    gpu: str = "L40S"
    image: str = "lmsysorg/sglang:dev"
    force_image_build: bool = False
    install_sglang_nightly: bool = False
    sglang_nightly_revision: str = "main"
    port: int = 8000
    extra_args: Tuple[str, ...] = ()
    secret_names: Tuple[str, ...] = ()
    cache_volume: str = "decisionworld-huggingface-cache"
    cache_path: str = "/cache/huggingface"
    min_containers: int = 0
    scaledown_window: int = 300
    max_concurrent_inputs: int = 32
    startup_timeout: int = 600
    requires_proxy_auth: bool = False

    def server(self) -> SGLangDeployment:
        """Return the SGLang specification used inside the Modal container."""

        return SGLangDeployment(
            model=self.model,
            served_model_name=self.served_model_name,
            host="0.0.0.0",
            port=self.port,
            extra_args=self.extra_args,
        )

    def app(self) -> Any:
        """Create the Modal app consumed by ``modal deploy``."""

        try:
            import modal
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Modal deployment requires `pip install decisionworld[modal]`"
            ) from error

        app = modal.App(self.app_name)
        image = modal.Image.from_registry(
            self.image,
            force_build=self.force_image_build,
        )
        if self.install_sglang_nightly:
            image = image.run_commands(
                "uv pip install --python /opt/sglang/bin/python "
                "--reinstall --no-deps "
                "'sglang @ git+https://github.com/sgl-project/sglang.git@"
                f"{self.sglang_nightly_revision}#subdirectory=python'",
            )
        image = (
            image.entrypoint([])
            .env({"HF_HOME": self.cache_path})
            .pip_install("gymnasium>=0.29,<2")
            .add_local_python_source("decisionworld", copy=True)
        )
        volume = modal.Volume.from_name(
            self.cache_volume,
            create_if_missing=True,
        )
        secrets = [modal.Secret.from_name(name) for name in self.secret_names]
        specification = self.server()
        startup_timeout = self.startup_timeout
        requires_proxy_auth = self.requires_proxy_auth

        @app.cls(
            image=image,
            gpu=self.gpu,
            serialized=True,
            volumes={self.cache_path: volume},
            secrets=secrets,
            min_containers=self.min_containers,
            scaledown_window=self.scaledown_window,
            startup_timeout=startup_timeout,
        )
        @modal.concurrent(max_inputs=self.max_concurrent_inputs)
        class SGLangServer:
            @modal.enter()
            def start(self) -> None:
                self.server = replace(
                    specification,
                    python_executable=sys.executable,
                ).start(timeout=startup_timeout)

            @modal.web_server(
                port=self.port,
                startup_timeout=startup_timeout,
                requires_proxy_auth=requires_proxy_auth,
            )
            def serve(self) -> None:
                pass

            @modal.exit()
            def stop(self) -> None:
                self.server.stop()

        return app

    def deploy(
        self,
        *,
        environment_name: Optional[str] = None,
        tag: str = "",
        strategy: str = "rolling",
        show_progress: bool = True,
    ) -> Any:
        """Build and deploy the server directly through Modal's Python SDK."""

        try:
            import modal
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Modal deployment requires `pip install decisionworld[modal]`"
            ) from error
        app = self.app()
        output = modal.enable_output() if show_progress else nullcontext()
        with output:
            return app.deploy(
                environment_name=environment_name,
                tag=tag,
                strategy=strategy,
            )
