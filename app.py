# app.py
# -*- coding: utf-8 -*-

import os, threading, unicodedata, re, random, json
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from keras import layers

# ///////// Config general ////////////
APP_TITULO = "📬 RN Correos"
CATEGORIAS = ["Trabajo", "Personal", "Promociones", "Social", "Spam"]
CATEGORIAS_EMOJI = {
    "Trabajo": "📂 Trabajo",
    "Personal": "👤 Personal",
    "Promociones": "🏷️ Promociones",
    "Social": "🌐 Social",
    "Spam": "🚫 Spam",
}

# ///////// Limitar vocabulario TF-IDF ///////////
TFIDF_MAX_FEATURES = 20000

# ///////// Normalización de texto (emojis/símbolos) ////////////
_EMOJI_RANGES = [
    (0x1F300, 0x1FAFF),
    (0x1F1E6, 0x1F1FF),
    (0x2600, 0x26FF),
    (0x2700, 0x27BF),
]
def _is_emoji_or_symbol(ch: str) -> bool:
    cp = ord(ch)
    if any(a <= cp <= b for (a, b) in _EMOJI_RANGES):
        return True
    cat = unicodedata.category(ch)
    return cat.startswith(("So", "Cs", "Co"))

def limpiar_emojis_simbolos(s: str) -> str:
    return "".join(ch for ch in s or "" if not _is_emoji_or_symbol(ch))

def normalizar_txt(s: str) -> str:
    s = limpiar_emojis_simbolos(s or "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"https?://\S+", "<url>", s)
    s = re.sub(r"@\w+", "<user>", s)
    s = re.sub(r"#\w+", "<hashtag>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# /////// Tkinter ///////
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITULO)
        self.geometry("1220x780")
        self.minsize(1040, 700)

        # /////// Estado ML ///////
        self.vectorizador = None
        self.rn_model = None
        self.class_to_index = {c: i for i, c in enumerate(CATEGORIAS)}
        self.index_to_class = {i: c for c, i in self.class_to_index.items()}

        # /////// Datos/UI //////
        self.df = None
        self.index_map = {c: [] for c in CATEGORIAS}

        # /////// Métricas y paths //////
        self.partition_mode = "—"
        self.metricas_train = (np.nan, np.nan)
        self.metricas_val = (np.nan, np.nan)
        self.metricas_test = (np.nan, np.nan)
        self.path_curvas = os.path.join("reportes", "curvas_rn.png")
        self.path_matriz = os.path.join("reportes", "matriz_confusion_rn.png")
        self.path_reporte = os.path.join("reportes", "metricas_rn.txt")
        self.seed_usada = None  

        # /////// Hiperparámetros UI
        self.hp_epochs = tk.IntVar(value=30)
        self.hp_batch = tk.IntVar(value=32)
        self.hp_lr = tk.DoubleVar(value=1e-3)
        self.hp_pat = tk.IntVar(value=5)
        self.hp_hidden = tk.IntVar(value=128)
        self.hp_drop = tk.DoubleVar(value=0.4)

        self._build_ui()
        self.after(120, self._poblar_bandeja_silencioso)

    def ui_post(self, fn, *args, **kwargs):
        """Ejecuta fn en el hilo de Tk de forma segura."""
        self.after(0, lambda: fn(*args, **kwargs))

    # //////// Interfaz ////////
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TLabel", padding=2)
        style.configure("TLabelframe", padding=6)
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"))

        self.columnconfigure(0, weight=5)
        self.columnconfigure(1, weight=4)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)

        # //////// Bandeja de Correos ////////
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=12, pady=10)
        ttk.Label(left, text="Bandeja", style="Header.TLabel").pack(anchor="w", pady=(0, 6))

        cont = ttk.Frame(left)
        cont.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(cont, highlightthickness=0)
        sb_y = ttk.Scrollbar(cont, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb_y.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb_y.pack(side="right", fill="y")

        self.bandeja_inner = ttk.Frame(self.canvas)
        self.canvas_window = self.canvas.create_window((0, 0), window=self.bandeja_inner, anchor="nw")
        self.bandeja_inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.canvas_window, width=e.width))
        self.canvas.bind_all("<MouseWheel>", self._mousewheel_scroll)
        self.bandeja_inner.columnconfigure(0, weight=1)

        self.listas = {}
        self.labels_contador = {}
        for i, cat in enumerate(CATEGORIAS):
            box = ttk.LabelFrame(self.bandeja_inner, text=CATEGORIAS_EMOJI[cat])
            box.grid(row=i, column=0, sticky="nsew", padx=4, pady=6)
            header = ttk.Frame(box)
            header.pack(fill="x", padx=8, pady=(4, 0))
            self.labels_contador[cat] = ttk.Label(header, text="(0)", foreground="#666")
            self.labels_contador[cat].pack(side="right")
            frame_list = ttk.Frame(box)
            frame_list.pack(fill="both", expand=True, padx=8, pady=8)
            sb = ttk.Scrollbar(frame_list, orient="vertical")
            lb = tk.Listbox(
                frame_list,
                height=8,
                activestyle="none",
                exportselection=False,
                yscrollcommand=sb.set,
                font=("Segoe UI", 10),
                selectbackground="#d0e7ff",
                highlightthickness=0,
                borderwidth=1,
                relief="solid",
            )
            sb.config(command=lb.yview)
            lb.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            lb.bind("<<ListboxSelect>>", lambda e, c=cat: self._on_select(c, e))
            self.listas[cat] = lb

        right = ttk.Notebook(self)
        right.grid(row=0, column=1, sticky="nsew", padx=12, pady=10)
        self.nb_right = right

        # //////// Redacción de Nuevos Correos ////////
        tab_red = ttk.Frame(right)
        right.add(tab_red, text="Redactar ✍️")
        for r in (3,):
            tab_red.rowconfigure(r, weight=1)
        tab_red.columnconfigure(0, weight=1)

        ttk.Label(tab_red, text="Asunto").grid(row=0, column=0, sticky="w", padx=10, pady=(12, 2))
        self.ent_asunto = ttk.Entry(tab_red)
        self.ent_asunto.grid(row=1, column=0, sticky="ew", padx=10)
        ttk.Label(tab_red, text="Cuerpo").grid(row=2, column=0, sticky="w", padx=10, pady=(10, 2))
        self.txt_cuerpo = tk.Text(tab_red, height=10, wrap="word")
        self.txt_cuerpo.grid(row=3, column=0, sticky="nsew", padx=10)

        barra = ttk.Frame(tab_red)
        barra.grid(row=4, column=0, sticky="ew", padx=10, pady=(8, 10))
        ttk.Button(barra, text="✅ Clasificar y agregar", command=self.clasificar_y_agregar).pack(side="left")
        ttk.Button(barra, text="🧹 Limpiar", command=self._limpiar_redaccion).pack(side="left", padx=(8, 0))
        ttk.Button(barra, text="📥 Cargar modelo", command=self.cargar_modelo).pack(side="right")

        modelo = ttk.LabelFrame(tab_red, text="🧠 Parámetros de entrenamiento")
        modelo.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 10))
        g = ttk.Frame(modelo)
        g.pack(fill="x", expand=True, padx=6, pady=6)
        for i in range(6):
            g.columnconfigure(i, weight=1)
        ttk.Label(g, text="Épocas").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(g, from_=5, to=200, textvariable=self.hp_epochs, width=6).grid(row=1, column=0, sticky="w")
        ttk.Label(g, text="Tamaño de lote").grid(row=0, column=1, sticky="w")
        ttk.Spinbox(g, from_=8, to=256, increment=8, textvariable=self.hp_batch, width=6).grid(row=1, column=1, sticky="w")
        ttk.Label(g, text="Tasa de aprendizaje (Adam)").grid(row=0, column=2, sticky="w")
        ttk.Entry(g, textvariable=self.hp_lr, width=8).grid(row=1, column=2, sticky="w")
        ttk.Label(g, text="Parada temprana").grid(row=0, column=3, sticky="w")
        ttk.Spinbox(g, from_=1, to=10, textvariable=self.hp_pat, width=6).grid(row=1, column=3, sticky="w")
        ttk.Label(g, text="Neuronas").grid(row=0, column=4, sticky="w")
        ttk.Spinbox(g, from_=16, to=256, increment=16, textvariable=self.hp_hidden, width=6).grid(row=1, column=4, sticky="w")
        ttk.Label(g, text="Descarte").grid(row=0, column=5, sticky="w")
        ttk.Entry(g, textvariable=self.hp_drop, width=6).grid(row=1, column=5, sticky="w")

        acciones = ttk.Frame(modelo)
        acciones.pack(fill="x", padx=6, pady=(0, 8))
        ttk.Button(
            acciones,
            text="🧠 Entrenar red neuronal",
            command=lambda: threading.Thread(target=self._entrenar_rn_thread, daemon=True).start(),
        ).pack(fill="x")
        ttk.Button(acciones, text="📊 Ver métricas", command=self._mostrar_metricas_tab).pack(fill="x", pady=(6, 0))
        self.lbl_estado = ttk.Label(modelo, text="Estado: listo", foreground="#666")
        self.lbl_estado.pack(anchor="w", padx=8, pady=(6, 4))

        # //////// Métricas ////////
        self.tab_met = ttk.Frame(right)
        right.add(self.tab_met, text="Métricas 📊")
        self.tab_met.columnconfigure(0, weight=1)
        self.tab_met.rowconfigure(0, weight=1)

        met_cont = ttk.Frame(self.tab_met)
        met_cont.grid(row=0, column=0, sticky="nsew")
        self.met_canvas = tk.Canvas(met_cont, highlightthickness=0)
        met_sb = ttk.Scrollbar(met_cont, orient="vertical", command=self.met_canvas.yview)
        self.met_canvas.configure(yscrollcommand=met_sb.set)
        self.met_canvas.pack(side="left", fill="both", expand=True)
        met_sb.pack(side="right", fill="y")

        self.met_inner = ttk.Frame(self.met_canvas)
        self.met_win = self.met_canvas.create_window((0, 0), window=self.met_inner, anchor="nw")
        self.met_inner.bind("<Configure>", lambda e: self.met_canvas.configure(scrollregion=self.met_canvas.bbox("all")))
        self.met_canvas.bind("<Configure>", lambda e: self.met_canvas.itemconfigure(self.met_win, width=e.width))

        self.lbl_particion = ttk.Label(self.met_inner, text="Partición: —")
        self.lbl_particion.pack(anchor="w", padx=10, pady=(12, 2))
        self.lbl_train = ttk.Label(self.met_inner, text="[train] acc=—  f1m=—")
        self.lbl_train.pack(anchor="w", padx=10)
        self.lbl_val = ttk.Label(self.met_inner, text="[val]   acc=—  f1m=—")
        self.lbl_val.pack(anchor="w", padx=10)
        self.lbl_test = ttk.Label(self.met_inner, text="[test]  acc=—  f1m=—")
        self.lbl_test.pack(anchor="w", padx=10, pady=(0, 8))

        # //////// Curvas y Matriz ////////
        frm_curv = ttk.LabelFrame(self.met_inner, text="Curvas de entrenamiento (RN)")
        frm_curv.pack(fill="both", expand=True, padx=10, pady=(6, 10))
        self.canvas_curvas = tk.Label(frm_curv, borderwidth=1, relief="solid")
        self.canvas_curvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.img_curvas = None

        frm_mat = ttk.LabelFrame(self.met_inner, text="Matriz de confusión (RN)")
        frm_mat.pack(fill="both", expand=True, padx=10, pady=(0, 12))
        self.canvas_matriz = tk.Label(frm_mat, borderwidth=1, relief="solid")
        self.canvas_matriz.pack(fill="both", expand=True, padx=8, pady=8)
        self.img_matriz = None  

        # //////// Previsualización ////////
        prev = ttk.LabelFrame(self, text="🗂️ Previsualización")
        prev.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 12))
        prev.columnconfigure(0, weight=1)
        self.lbl_prev_asunto = ttk.Label(prev, text="Asunto: —", font=("Segoe UI", 10, "bold"))
        self.lbl_prev_asunto.grid(row=0, column=0, sticky="w", padx=10, pady=(6, 2))
        self.lbl_prev_etiqueta = ttk.Label(prev, text="Etiqueta: —", foreground="#666")
        self.lbl_prev_etiqueta.grid(row=0, column=0, sticky="e", padx=10, pady=(6, 2))
        self.txt_prev_cuerpo = tk.Text(prev, height=6, wrap="word", borderwidth=1, relief="solid")
        self.txt_prev_cuerpo.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))
        self.txt_prev_cuerpo.configure(state="disabled")

        barra_prev = ttk.Frame(prev)
        barra_prev.grid(row=2, column=0, sticky="e", padx=10, pady=(0, 8))
        ttk.Button(barra_prev, text="✏️ Corregir etiqueta", command=self._corregir_etiqueta).pack(side="right")

    # //////// Eventos y helpers ////////
    def _mousewheel_scroll(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def _on_select(self, categoria, event):
        lb = self.listas[categoria]
        if not lb.curselection():
            return
        pos = lb.curselection()[0]
        if pos >= len(self.index_map[categoria]):
            return
        df_idx = self.index_map[categoria][pos]
        fila = self.df.loc[df_idx] if (self.df is not None and df_idx in self.df.index) else None
        if fila is None:
            return
        asunto = str(fila.get("asunto", "(sin asunto)"))
        cuerpo = str(fila.get("cuerpo", ""))
        etiqueta = str(fila.get("etiqueta", "—"))
        self.lbl_prev_asunto.configure(text=f"Asunto: {asunto}")
        self.lbl_prev_etiqueta.configure(text=f"Etiqueta: {etiqueta}")
        self.txt_prev_cuerpo.configure(state="normal")
        self.txt_prev_cuerpo.delete("1.0", "end")
        self.txt_prev_cuerpo.insert("1.0", cuerpo)
        self.txt_prev_cuerpo.configure(state="disabled")

    # //////// Cargar Historial ////////
    def _poblar_bandeja_silencioso(self):
        try:
            if not os.path.exists("datos.csv"):
                self.df = pd.DataFrame(columns=["id", "asunto", "cuerpo", "etiqueta"])
                self.df.to_csv("datos.csv", index=False)
            else:
                self.df = pd.read_csv("datos.csv")

            self.df["asunto"] = self.df["asunto"].fillna("")
            self.df["cuerpo"] = self.df["cuerpo"].fillna("")

            # Avisar etiquetas desconocidas
            desconocidas = set(self.df["etiqueta"].dropna().unique()) - set(CATEGORIAS)
            if desconocidas:
                self.ui_post(messagebox.showwarning, "Etiquetas desconocidas",
                             f"Se ignorarán estas etiquetas en 'datos.csv': {', '.join(map(str, desconocidas))}")

            for lb in self.listas.values():
                lb.delete(0, "end")
            self.index_map = {c: [] for c in CATEGORIAS}

            for idx, row in self.df.iterrows():
                etiqueta = str(row.get("etiqueta", "")).strip()
                if etiqueta not in CATEGORIAS:
                    continue
                asunto = str(row.get("asunto", "")).strip() or "(sin asunto)"
                self.listas[etiqueta].insert("end", asunto)
                self.index_map[etiqueta].append(idx)

            self._actualizar_contadores()
            self._set_estado("Bandeja lista.")
        except Exception as e:
            self._set_estado(f"Error al poblar: {e}")

    # //////// Entrenamiento ////////
    def _entrenar_rn_thread(self):
        try:
            self.ui_post(self._set_estado, "Cargando datos…")
            df = pd.read_csv("datos.csv")
            for col in ["asunto", "cuerpo", "etiqueta"]:
                if col not in df.columns:
                    self.ui_post(messagebox.showerror, "Datos inválidos", f"Falta la columna '{col}' en datos.csv")
                    self.ui_post(self._set_estado, "Error en datos.")
                    return

            # //////// Normalización /////////
            df["texto"] = (df["asunto"].fillna("") + " " + df["cuerpo"].fillna("")).map(normalizar_txt)

            conteos = df["etiqueta"].value_counts().reindex(CATEGORIAS, fill_value=0)
            suficientes = (conteos >= 5).all()

            if not suficientes:
                # //////// 80/10/10, sin estratificar. /////////
                self.partition_mode = "80/10/10 (sin estratificar)"
                X_train, X_tmp, y_train, y_tmp = train_test_split(
                    df["texto"], df["etiqueta"], test_size=0.20, random_state=None, shuffle=True, stratify=None
                )
                X_val, X_test, y_val, y_test = train_test_split(
                    X_tmp, y_tmp, test_size=0.50, random_state=None, shuffle=True, stratify=None
                )
            else:
                self.partition_mode = "ESTRATIFICADO 70/15/15"
                X_train, X_tmp, y_train, y_tmp = train_test_split(
                    df["texto"], df["etiqueta"], test_size=0.30, random_state=None, stratify=df["etiqueta"]
                )
                X_val, X_test, y_val, y_test = train_test_split(
                    X_tmp, y_tmp, test_size=0.50, random_state=None, stratify=y_tmp
                )

            # //////// Hiperparámetros ////////
            epochs = max(5, int(self.hp_epochs.get()))
            batch = max(8, int(self.hp_batch.get()))
            lr = float(self.hp_lr.get())
            pat = max(1, int(self.hp_pat.get()))
            hidden = max(16, int(self.hp_hidden.get()))
            drop = min(0.8, max(0.0, float(self.hp_drop.get())))

            # //////// Seed aleatoria ////////
            self.seed_usada = int(random.randrange(1_000_000_000))
            np.random.seed(self.seed_usada)
            tf.random.set_seed(self.seed_usada)
            random.seed(self.seed_usada)

            self.ui_post(self._set_estado, "Vectorizando…")
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, max_features=TFIDF_MAX_FEATURES)
            Xtr = vec.fit_transform(X_train).astype(np.float32)
            Xva = vec.transform(X_val).astype(np.float32)
            Xte = vec.transform(X_test).astype(np.float32)

            classes = CATEGORIAS
            class_to_index = {c: i for i, c in enumerate(classes)}
            index_to_class = {i: c for c, i in class_to_index.items()}
            ytr = np.array([class_to_index.get(y, -1) for y in y_train], dtype=np.int64)
            yva = np.array([class_to_index.get(y, -1) for y in y_val], dtype=np.int64)
            yte = np.array([class_to_index.get(y, -1) for y in y_test], dtype=np.int64)

            mask_tr = ytr >= 0; Xtr = Xtr[mask_tr]; ytr = ytr[mask_tr]
            mask_va = yva >= 0; Xva = Xva[mask_va]; yva = yva[mask_va]
            mask_te = yte >= 0; Xte = Xte[mask_te]; yte = yte[mask_te]

            self.ui_post(self._set_estado, "Entrenando red neuronal…")
            model = keras.Sequential([
                layers.Input(shape=(Xtr.shape[1],), dtype="float32"),
                layers.Dense(hidden, activation="relu"),
                layers.Dropout(drop),
                layers.Dense(len(classes), activation="softmax"),
            ])
            model.compile(
                optimizer=keras.optimizers.Adam(lr),
                loss=keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )

            os.makedirs("modelos", exist_ok=True)
            os.makedirs("reportes", exist_ok=True)

            ckpt_path = os.path.join("modelos", "rn_mejor.keras")
            ckpt = keras.callbacks.ModelCheckpoint(
                ckpt_path, monitor="val_accuracy", mode="max",
                save_best_only=True, save_weights_only=False
            )
            es = keras.callbacks.EarlyStopping(patience=pat, restore_best_weights=True, monitor="val_accuracy")

            hist = model.fit(
                Xtr.toarray(), ytr,
                validation_data=(Xva.toarray(), yva),
                epochs=epochs, batch_size=batch, verbose=0,
                callbacks=[es, ckpt],
            )

            ep = range(1, len(hist.history["loss"]) + 1)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.6), dpi=110)

            # //////// Gráfica de Pérdida ////////
            ax1.plot(ep, hist.history["loss"], label="train_loss")
            if "val_loss" in hist.history:
                ax1.plot(ep, hist.history["val_loss"], label="val_loss")
            ax1.set_title("Pérdida por época")
            ax1.set_xlabel("Época")
            ax1.set_ylabel("Pérdida (entropía cruzada)")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            # //////// Gráfica de Exactitud ////////
            ax2.plot(ep, hist.history["accuracy"], label="train_acc")
            if "val_accuracy" in hist.history:
                ax2.plot(ep, hist.history["val_accuracy"], label="val_acc")
            ax2.set_title("Exactitud por época")
            ax2.set_xlabel("Época")
            ax2.set_ylabel("Exactitud")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

            fig.tight_layout()
            plt.savefig(self.path_curvas, bbox_inches="tight")
            plt.close()

            def eval_split(X, y_true):
                y_prob = model.predict(X.toarray(), verbose=0)
                y_pred = np.argmax(y_prob, axis=1)
                return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro"), y_pred

            acc_tr, f1_tr, _ = eval_split(Xtr, ytr)
            acc_va, f1_va, _ = eval_split(Xva, yva)
            acc_te, f1_te, ypred_te = eval_split(Xte, yte)
            self.metricas_train = (acc_tr, f1_tr)
            self.metricas_val = (acc_va, f1_va)
            self.metricas_test = (acc_te, f1_te)

            # //////// Matriz de Confusión ////////
            cm = confusion_matrix(yte, ypred_te, labels=list(range(len(classes))))
            plt.figure(figsize=(5.8, 4.4))
            plt.imshow(cm, interpolation="nearest"); plt.title("Matriz de confusión (RN)")
            plt.colorbar()
            ticks = np.arange(len(classes))
            plt.xticks(ticks, [index_to_class[i] for i in ticks], rotation=45, ha="right")
            plt.yticks(ticks, [index_to_class[i] for i in ticks])
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, cm[i, j], ha="center", va="center")
            plt.tight_layout(); plt.ylabel("Verdadero"); plt.xlabel("Predicho")
            plt.savefig(self.path_matriz, bbox_inches="tight"); plt.close()

            # //////// Guardado de Artefactos ////////
            model.save(os.path.join("modelos", "rn.keras"))
            joblib.dump(vec, os.path.join("modelos", "vectorizador_tfidf.pkl"))
            with open(os.path.join("modelos", "clases.json"), "w", encoding="utf8") as f:
                json.dump({"classes": classes}, f, ensure_ascii=False, indent=2)

            def dist_por_clase(y_np):
                s = pd.Series(y_np).value_counts().reindex(range(len(classes)), fill_value=0).astype(int)
                return {index_to_class[i]: int(s[i]) for i in s.index}

            dist_tr = dist_por_clase(ytr)
            dist_va = dist_por_clase(yva)
            dist_te = dist_por_clase(yte)

            with open(self.path_reporte, "w", encoding="utf8") as f:
                f.write("RN Correos — Reporte de métricas\n")
                f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Seed usada: {self.seed_usada}\n")
                f.write(f"Partición: {self.partition_mode}\n")
                f.write(f"Tamaños: train={len(ytr)}  val={len(yva)}  test={len(yte)}\n")
                conteos_tot = df["etiqueta"].value_counts().reindex(CATEGORIAS, fill_value=0)
                f.write("Conteo total por clase:\n")
                for c in CATEGORIAS:
                    f.write(f"  - {c}: {int(conteos_tot.get(c,0))}\n")
                f.write("Distribución por split:\n")
                f.write(f"  train: {dist_tr}\n")
                f.write(f"  val  : {dist_va}\n")
                f.write(f"  test : {dist_te}\n")
                f.write("\nHiperparámetros:\n")
                f.write(f"  Dense({hidden}, relu) -> Dropout({drop}) -> Dense(5, softmax)\n")
                f.write(f"  Adam(lr={lr}); batch_size={batch}; epochs={epochs}; EarlyStopping(patience={pat})\n")
                f.write(f"  Vectorizador: Tfidf(ngram_range=(1,2), min_df=1, max_df=0.95, max_features={TFIDF_MAX_FEATURES})\n")
                f.write("\nResultados:\n")
                f.write(f"  [train] acc={acc_tr:.4f}  f1m={f1_tr:.4f}\n")
                f.write(f"  [val]   acc={acc_va:.4f}  f1m={f1_va:.4f}\n")
                f.write(f"  [test]  acc={acc_te:.4f}  f1m={f1_te:.4f}\n")
                f.write("\nArtefactos: modelos/rn_mejor.keras, modelos/rn.keras, modelos/vectorizador_tfidf.pkl,\n")
                f.write("           reportes/curvas_rn.png, reportes/matriz_confusion_rn.png, reportes/metricas_rn.txt\n")

            def activar():
                self.rn_model = model
                self.vectorizador = vec
                self.class_to_index = class_to_index
                self.index_to_class = index_to_class
                self._set_estado("RN entrenada y activa.")
                self._mostrar_metricas_tab()
                messagebox.showinfo("Red neuronal",
                                    f"Entrenamiento completado.\nSeed usada: {self.seed_usada}\n"
                                    f"Mejor modelo guardado y reporte generado.")
            self.ui_post(activar)

        except Exception as e:
            self.ui_post(messagebox.showerror, "Error al entrenar RN", str(e))
            self.ui_post(self._set_estado, "Error al entrenar RN.")

    def _mostrar_metricas_tab(self):
        self.lbl_particion.configure(text=f"Partición: {self.partition_mode}")
        def fmt(x): return "—" if np.isnan(x) else f"{x:.3f}"
        tr_acc, tr_f1 = self.metricas_train
        va_acc, va_f1 = self.metricas_val
        te_acc, te_f1 = self.metricas_test
        self.lbl_train.configure(text=f"[train] acc={fmt(tr_acc)}  f1m={fmt(tr_f1)}")
        self.lbl_val.configure(text=f"[val]   acc={fmt(va_acc)}  f1m={fmt(va_f1)}")
        self.lbl_test.configure(text=f"[test]  acc={fmt(te_acc)}  f1m={fmt(te_f1)}")

        try:
            if os.path.exists(self.path_curvas):
                self.img_curvas = tk.PhotoImage(file=self.path_curvas)
                self.canvas_curvas.configure(image=self.img_curvas)
            if os.path.exists(self.path_matriz):
                self.img_matriz = tk.PhotoImage(file=self.path_matriz)
                self.canvas_matriz.configure(image=self.img_matriz)
        except Exception:
            pass
        self.nb_right.select(self.tab_met)

    # //////// Clasificador ////////
    def clasificar_y_agregar(self):
        if self.rn_model is None or self.vectorizador is None:
            messagebox.showwarning("Modelo no entrenado", "Entrena o carga la red neuronal antes de clasificar.")
            return
        asunto = self.ent_asunto.get().strip()
        cuerpo = self.txt_cuerpo.get("1.0", "end").strip()
        if not asunto and not cuerpo:
            messagebox.showwarning("Falta texto", "Escribe al menos el asunto o el cuerpo.")
            return

        texto = normalizar_txt(f"{asunto} {cuerpo}")
        X = self.vectorizador.transform([texto]).astype(np.float32)
        yprob = self.rn_model.predict(X.toarray(), verbose=0)[0]
        idx = int(np.argmax(yprob))
        etiqueta = self.index_to_class[idx]
        confianza = float(yprob[idx])

        asunto_view = asunto if asunto else "(sin asunto)"

        if self.df is None or self.df.empty:
            self.df = pd.DataFrame(columns=["id", "asunto", "cuerpo", "etiqueta"])
        new_id = int((self.df["id"].max() + 1) if ("id" in self.df.columns and self.df["id"].notna().any()) else 1)
        nueva = {"id": new_id, "asunto": asunto_view, "cuerpo": cuerpo, "etiqueta": etiqueta}
        self.df = pd.concat([self.df, pd.DataFrame([nueva])], ignore_index=True)
        try:
            self.df.to_csv("datos.csv", index=False)
        except Exception as e:
            messagebox.showerror("Guardado", f"No se pudo escribir datos.csv.\nDetalle: {e}")

        self.listas[etiqueta].insert(0, asunto_view)
        idx_df_nuevo = self.df.index[-1]
        self.index_map[etiqueta].insert(0, idx_df_nuevo)
        self._actualizar_contadores()

        messagebox.showinfo("Clasificado", f"Etiqueta: {etiqueta}\nConfianza: {confianza:.2f}")
        self._limpiar_redaccion()

    # //////// Carga de Modeloo ////////
    def cargar_modelo(self):
        try:
            model_path = os.path.join("modelos", "rn_mejor.keras")
            vec_path = os.path.join("modelos", "vectorizador_tfidf.pkl")
            clases_path = os.path.join("modelos", "clases.json")
            if not (os.path.exists(model_path) and os.path.exists(vec_path) and os.path.exists(clases_path)):
                messagebox.showwarning("Faltan artefactos",
                                       "No se encontraron artefactos completos en 'modelos/'. "
                                       "Entrena primero o verifica archivos.")
                return
            model = keras.models.load_model(model_path)
            vec = joblib.load(vec_path)
            with open(clases_path, "r", encoding="utf8") as f:
                classes = json.load(f).get("classes", CATEGORIAS)

            class_to_index = {c: i for i, c in enumerate(classes)}
            index_to_class = {i: c for c, i in class_to_index.items()}

            self.rn_model = model
            self.vectorizador = vec
            self.class_to_index = class_to_index
            self.index_to_class = index_to_class

            self._set_estado("Modelo cargado y activo.")
            messagebox.showinfo("Cargar modelo", "Modelo y vectorizador cargados correctamente.")
        except Exception as e:
            messagebox.showerror("Cargar modelo", f"No se pudo cargar el modelo.\nDetalle: {e}")

    def _corregir_etiqueta(self):
        etiqueta_actual = self.lbl_prev_etiqueta.cget("text").replace("Etiqueta: ", "").strip()
        asunto_line = self.lbl_prev_asunto.cget("text")
        asunto_actual = asunto_line.replace("Asunto: ", "").strip()
        if etiqueta_actual not in CATEGORIAS or not asunto_actual or asunto_actual == "—":
            messagebox.showinfo("Corregir etiqueta", "Selecciona un correo en la bandeja para corregir.")
            return

        nueva = simpledialog.askstring("Corregir etiqueta",
                                       f"Etiqueta actual: {etiqueta_actual}\n"
                                       f"Ingrese nueva etiqueta {CATEGORIAS}:")
        if not nueva:
            return
        nueva = nueva.strip()
        if nueva not in CATEGORIAS:
            messagebox.showwarning("Etiqueta inválida", f"Debe ser una de: {CATEGORIAS}")
            return

        df_idx = None
        for idx, row in self.df.iterrows():
            if str(row.get("asunto", "")).strip() == asunto_actual and str(row.get("etiqueta", "")) == etiqueta_actual:
                df_idx = idx
                break
        if df_idx is None:
            messagebox.showwarning("No encontrado", "No se pudo localizar el correo a corregir.")
            return

        self.df.at[df_idx, "etiqueta"] = nueva
        try:
            self.df.to_csv("datos.csv", index=False)
        except Exception as e:
            messagebox.showerror("Guardado", f"No se pudo escribir datos.csv.\nDetalle: {e}")
            return

        self._poblar_bandeja_silencioso()
        messagebox.showinfo("Corregido", f"Etiqueta cambiada a: {nueva}")

    # //////// Utilidades ////////
    def _actualizar_contadores(self):
        for cat in CATEGORIAS:
            self.labels_contador[cat].configure(text=f"({self.listas[cat].size()})")

    def _limpiar_redaccion(self):
        self.ent_asunto.delete(0, "end")
        self.txt_cuerpo.delete("1.0", "end")

    def _set_estado(self, txt):
        self.lbl_estado.configure(text=f"Estado: {txt}")

# //////// Main ////////
if __name__ == "__main__":
    App().mainloop()
