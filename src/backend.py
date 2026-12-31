"""Everything the desktop app can ask for. Knows nothing about windows, so it runs and is tested without one."""
import threading
from dataclasses import asdict, dataclass

from config import app_config
from src.tools import download_progress, hardware, model_catalog, model_store, text_files

USER, APP = "You", "BetterBot"


@dataclass(frozen=True)
class Message:
    sender: str         # USER or APP
    text: str


class Backend:
    def __init__(self, models_dir=app_config.MODELS_DIR):
        self.active_model = None        # the CompatibleModel in use: downloaded, but not loaded into memory yet
        self.models_dir = models_dir
        self._cancelled = threading.Event()
        self.conversation = []          # every Message so far, oldest first
        self._specs = None
        self._found = None              # the last search result; None = not searched yet

    def system_specs(self):
        """This PC's specs, checked once."""
        if self._specs is None:
            self._specs = hardware.check_system()
        return self._specs

    def downloaded_models(self):
        """The models already on this PC that fit it. Needs no internet."""
        fields = ("name", "parameters", "downloads", "download_gb")
        return self._that_fit([model_catalog.HubModel(**{field: details[field] for field in fields})
                               for details in model_store.downloaded_models(self.models_dir)])

    def search_models(self):
        """Looks on Hugging Face for popular models that fit this PC. Slow: needs the internet."""
        models = model_catalog.fetch_models(app_config.MODELS_TO_SEARCH, app_config.MIN_PARAMETERS)
        self._found = self._that_fit(models)

    @property
    def searched(self):
        return self._found is not None

    def available_models(self):
        """The models the search found that are not downloaded yet."""
        downloaded = {model.name for model in self.downloaded_models()}
        return [model for model in self._found or [] if model.name not in downloaded]

    def is_downloaded(self, model):
        return any(model.name == other.name for other in self.downloaded_models())

    def activate_model(self, model, on_progress):
        """Makes a model the active one, downloading it first if needed.
        on_progress gets a download_progress.Progress. False = the download was cancelled. Then, and if it fails, the active model stays as it was."""
        if not self.is_downloaded(model):
            self._cancelled.clear()
            meter = download_progress.ProgressMeter()
            try:
                model_store.download_model(self.models_dir, model.name, asdict(model),
                                           lambda done, total: on_progress(meter.update(done, total)),
                                           self._cancelled.is_set)
            except model_store.DownloadCancelled:
                return False
        self.active_model = model
        return True

    def cancel_download(self):
        """Stops a running download soon. What was downloaded is kept, so choosing the model again continues it."""
        self._cancelled.set()

    def _that_fit(self, models):
        """On the GPU if this PC has one, otherwise on its CPU."""
        specs = self.system_specs()
        if specs.device == "GPU":
            memory_gib = specs.gpu_memory_gib * app_config.GPU_MEMORY_SHARE
            precisions = {"16-bit": app_config.FULL_BYTES, "4-bit": app_config.FOUR_BIT_BYTES}
        else:
            memory_gib = specs.ram_gib * app_config.RAM_SHARE
            precisions = {"16-bit": app_config.FULL_BYTES}
        return model_catalog.compatible_models(models, memory_gib, precisions, app_config.OVERHEAD_GIB)

    def add_user_message(self, text):
        return self._add(USER, text)

    def answer(self):
        """Adds and returns the app's answer to the conversation so far. No model runs here yet, and it says so."""
        if self.active_model is None:
            return self._add(APP, "No model is active. Choose one with the button at the bottom right.")
        return self._add(APP, f"{self.active_model.name} is downloaded, but running models is not built into the app yet.")

    def read_text_file(self, path):
        return text_files.read_text_file(path, app_config.MAX_TEXT_FILE_BYTES)

    def _add(self, sender, text):
        message = Message(sender, text)
        self.conversation.append(message)
        return message
