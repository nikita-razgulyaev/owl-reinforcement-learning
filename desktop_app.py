"""
Desktop launcher for trained OwlBiped PPO checkpoints.
The 3D simulation is rendered by MuJoCo's native viewer in a separate window.
"""
import os
import re
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"


def checkpoint_steps(path: Path) -> int | None:
    match = re.search(r"owl_(?:4toe_|bird_ref_)?(\d+)_steps", path.stem)
    return int(match.group(1)) if match else None


class OwlTrainingViewer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Owl Biped — просмотр результата обучения")
        self.root.geometry("700x590")
        self.root.minsize(620, 540)
        self.process: subprocess.Popen | None = None

        self.model_var = tk.StringVar()
        self.speed_var = tk.DoubleVar(value=0.08)
        self.gait_frequency_var = tk.DoubleVar(value=1.2)
        self.step_length_var = tk.DoubleVar(value=0.12)
        self.slow_mo_var = tk.DoubleVar(value=1.0)
        self.status_var = tk.StringVar(value="Готово к запуску")
        self._build_ui()
        self.refresh_models()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(500, self.poll_process)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer, text="Результат обучения совы",
            font=("Segoe UI", 17, "bold")
        ).pack(anchor="w")
        ttk.Label(
            outer,
            text="Четырёхпалые совиные лапы. Эталон: движение вперёд, перенос лапы по дуге и горизонтальная постановка всех пальцев одновременно. Выберите PPO-модель и запустите MuJoCo.",
            wraplength=560
        ).pack(anchor="w", pady=(5, 16))

        model_box = ttk.LabelFrame(outer, text="Обученная модель", padding=12)
        model_box.pack(fill="x")
        row = ttk.Frame(model_box)
        row.pack(fill="x")
        self.model_combo = ttk.Combobox(
            row, textvariable=self.model_var, state="readonly"
        )
        self.model_combo.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Обновить", command=self.refresh_models).pack(
            side="left", padx=(8, 0)
        )
        self.model_info = ttk.Label(model_box, text="Контрольная точка не выбрана")
        self.model_info.pack(anchor="w", pady=(8, 0))
        self.model_combo.bind("<<ComboboxSelected>>", self.update_model_info)

        speed_box = ttk.LabelFrame(outer, text="Скорость движения", padding=12)
        speed_box.pack(fill="x", pady=12)
        speed_row = ttk.Frame(speed_box)
        speed_row.pack(fill="x")
        ttk.Label(speed_row, text="Команда скорости:").pack(side="left")
        self.speed_value = ttk.Label(
            speed_row, text="0.08 м/с", font=("Segoe UI", 10, "bold")
        )
        self.speed_value.pack(side="right")
        scale = ttk.Scale(
            speed_box, from_=0.0, to=0.22, variable=self.speed_var,
            command=self.update_speed_label
        )
        scale.pack(fill="x", pady=(8, 0))
        ttk.Label(
            speed_box, text="0.00 м/с — стоять     0.22 м/с — максимальная команда",
            foreground="#666666"
        ).pack(anchor="w", pady=(3, 0))

        reference_box = ttk.LabelFrame(outer, text="Эталонная походка — вперёд, полная стопа (без PPO)", padding=12)
        reference_box.pack(fill="x", pady=(0, 10))
        ref_row = ttk.Frame(reference_box)
        ref_row.pack(fill="x")
        ttk.Label(ref_row, text="Частота (Гц):").pack(side="left")
        ttk.Spinbox(ref_row, from_=0.3, to=3.0, increment=0.1, width=6,
                    textvariable=self.gait_frequency_var).pack(side="left", padx=(4, 14))
        ttk.Label(ref_row, text="Шаг (см):").pack(side="left")
        ttk.Spinbox(ref_row, from_=4, to=35, increment=1, width=6,
                    textvariable=self.step_length_var).pack(side="left", padx=4)
        ref_row2 = ttk.Frame(reference_box)
        ref_row2.pack(fill="x", pady=(8, 0))
        ttk.Label(ref_row2, text="Замедление:").pack(side="left")
        ttk.Spinbox(ref_row2, from_=1, to=5, increment=0.5, width=6,
                    textvariable=self.slow_mo_var).pack(side="left", padx=4)
        self.reference_button = ttk.Button(
            reference_box, text="Просмотр эталонной походки",
            command=self.start_reference_preview
        )
        self.reference_button.pack(anchor="w", pady=(10, 0))
        ttk.Label(reference_box,
                  text="Откроется MuJoCo: стопа поднимается, выносится вперёд и опускается горизонтально всей контактной поверхностью. PPO-модель не нужна.",
                  foreground="#555555", wraplength=540).pack(anchor="w", pady=(5, 0))

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(2, 10))
        self.start_button = ttk.Button(
            controls, text="Запустить 3D-визуализацию",
            command=self.start_simulation
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            controls, text="Остановить", command=self.stop_simulation,
            state="disabled"
        )
        self.stop_button.pack(side="left", padx=8)

        ttk.Separator(outer).pack(fill="x", pady=6)
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")
        ttk.Label(
            outer,
            text="3D-сцена откроется в отдельном окне MuJoCo. Закройте его или нажмите «Остановить», чтобы завершить просмотр.",
            wraplength=560, foreground="#555555"
        ).pack(anchor="w", pady=(7, 0))

    def refresh_models(self):
        RUNS_DIR.mkdir(exist_ok=True)
        # Skip broken/incomplete ZIP checkpoints rather than selecting them by filename.
        import zipfile
        models = []
        for candidate in RUNS_DIR.glob("*.zip"):
            try:
                with zipfile.ZipFile(candidate) as archive:
                    names = set(archive.namelist())
                    if not {"data", "policy.pth", "policy.optimizer.pth"}.issubset(names):
                        continue
                    if archive.testzip() is not None:
                        continue
                models.append(candidate)
            except (OSError, zipfile.BadZipFile, RuntimeError):
                continue
        # Prefer the new reference-gait policy. Its observation space (41 values)
        # differs from legacy policies (31 values), so do not mix them in one list.
        reference_models = [p for p in models if p.stem.startswith("owl_bird_flat_")]
        if not reference_models:
            reference_models = [p for p in models if p.stem.startswith("owl_bird_ref_")]
        if reference_models:
            models = reference_models
        models.sort(key=lambda p: checkpoint_steps(p) or -1)
        labels = [p.name for p in models]
        self.model_combo["values"] = labels
        if labels:
            current = self.model_var.get()
            self.model_var.set(current if current in labels else labels[-1])
            self.update_model_info()
        else:
            self.model_var.set("")
            self.model_info.config(text="В папке runs пока нет файлов моделей *.zip")
        self._set_running(self.process is not None and self.process.poll() is None)

    def selected_model(self) -> Path | None:
        name = self.model_var.get()
        path = RUNS_DIR / name if name else None
        return path if path and path.is_file() else None

    def update_model_info(self, _event=None):
        path = self.selected_model()
        if not path:
            self.model_info.config(text="Модель не выбрана")
            return
        steps = checkpoint_steps(path)
        if steps is not None:
            detail = f"{steps:,} шагов обучения".replace(",", " ")
        else:
            detail = "Итоговая или пользовательская модель"
        self.model_info.config(text=f"{path.name}  •  {detail}")

    def update_speed_label(self, _value=None):
        value = self.speed_var.get()
        self.speed_value.config(text=f"{value:.2f} м/с")

    def start_simulation(self):
        if self.process is not None and self.process.poll() is None:
            return
        model = self.selected_model()
        if model is None:
            messagebox.showwarning(
                "Модель не найдена",
                "Сначала выберите существующую модель в папке runs."
            )
            return
        command = [
            sys.executable, str(ROOT / "play.py"), str(model),
            "--command", f"{self.speed_var.get():.3f}"
        ]
        try:
            kwargs = {"cwd": str(ROOT)}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            self.process = subprocess.Popen(command, **kwargs)
            self.status_var.set(f"Запущена модель: {model.name}")
            self._set_running(True)
        except Exception as exc:
            self.process = None
            messagebox.showerror("Не удалось запустить MuJoCo", str(exc))

    def start_reference_preview(self):
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("Просмотр уже запущен", "Сначала остановите текущее окно MuJoCo.")
            return
        try:
            frequency = float(self.gait_frequency_var.get())
            step_length = float(self.step_length_var.get()) / 100.0
            slow_mo = float(self.slow_mo_var.get())
            speed = float(self.speed_var.get())
            if frequency <= 0 or step_length <= 0 or slow_mo <= 0:
                raise ValueError("Параметры должны быть больше нуля")
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Неверные параметры", str(exc))
            return
        command = [
            sys.executable, str(ROOT / "preview_reference.py"),
            "--speed", f"{speed:.3f}",
            "--gait-frequency", f"{frequency:.2f}",
            "--step-length", f"{step_length:.3f}",
            "--slow-mo", f"{slow_mo:.2f}",
        ]
        try:
            kwargs = {"cwd": str(ROOT)}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            self.process = subprocess.Popen(command, **kwargs)
            self.status_var.set("Запущен просмотр эталонной походки (без PPO)")
            self._set_running(True)
        except Exception as exc:
            self.process = None
            messagebox.showerror("Не удалось запустить MuJoCo", str(exc))

    def stop_simulation(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        self.status_var.set("Просмотр остановлен")
        self._set_running(False)

    def poll_process(self):
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self.status_var.set(
                "Окно MuJoCo закрыто" if code == 0
                else f"Процесс завершился с кодом {code}"
            )
            self._set_running(False)
        self.root.after(500, self.poll_process)

    def _set_running(self, running: bool):
        self.start_button.config(state="disabled" if running else "normal")
        self.reference_button.config(state="disabled" if running else "normal")
        self.stop_button.config(state="normal" if running else "disabled")

    def on_close(self):
        self.stop_simulation()
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if os.name == "nt" else "clam")
    except tk.TclError:
        pass
    OwlTrainingViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
