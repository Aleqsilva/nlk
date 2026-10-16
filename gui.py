import tkinter as tk
from tkinter import messagebox

from mutacoes import identifica_genero, substituir_palavra, trocar_genero


class ModificadorFrasesGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Modificador de Frases")
        self.root.geometry("600x650")
        self.root.configure(bg="#F8F9FA")
        self.root.resizable(False, False)

        main_frame = tk.Frame(
            root,
            bg="#FFFFFF",
            highlightbackground="#F08C00",
            highlightthickness=2,
            bd=0,
        )
        main_frame.pack(padx=20, pady=20, fill="both", expand=True)

        title_label = tk.Label(
            main_frame,
            text="MODIFICADOR DE FRASES",
            font=("Helvetica", 20, "bold"),
            fg="#F08C00",
            bg="#FFFFFF",
        )
        title_label.pack(pady=(30, 20))

        lbl_input = tk.Label(
            main_frame,
            text="Digite uma frase:",
            font=("Helvetica", 12),
            fg="#333333",
            bg="#FFFFFF",
        )
        lbl_input.pack(anchor="w", padx=50, pady=(0, 5))

        input_container = tk.Frame(main_frame, bg="#FFFFFF")
        input_container.pack(fill="x", padx=50, pady=(0, 20))

        self.entry_phrase = tk.Entry(
            input_container,
            font=("Helvetica", 12),
            highlightbackground="#F08C00",
            highlightcolor="#F08C00",
            highlightthickness=2,
            bd=0,
        )
        self.entry_phrase.pack(
            side="left",
            fill="x",
            expand=True,
            ipady=8,
            padx=(0, 10),
        )
        self.placeholder = "Digite aqui..."
        self.entry_phrase.insert(0, self.placeholder)
        self.entry_phrase.bind("<FocusIn>", self._clear_placeholder)
        self.entry_phrase.bind("<Return>", lambda _event: self.processar_frase())

        btn_enter = self._create_button(
            input_container,
            "ENTER",
            self.processar_frase,
        )
        btn_enter.pack(side="right", ipadx=15, ipady=5)

        actions = [
            ("Alterar gênero gramatical", self.alterar_genero),
            ("Troca de palavras", self.trocar_palavras),
            ("Paráfrase", self.parafrasear),
        ]
        for text, command in actions:
            self._create_button(main_frame, text, command).pack(
                fill="x",
                padx=100,
                pady=6,
                ipady=4,
            )

        lbl_result = tk.Label(
            main_frame,
            text="Resultado:",
            font=("Helvetica", 12),
            fg="#333333",
            bg="#FFFFFF",
        )
        lbl_result.pack(anchor="w", padx=50, pady=(25, 5))

        self.result_box = tk.Label(
            main_frame,
            text="Resultado aqui...",
            font=("Helvetica", 14),
            fg="#666666",
            bg="#FFFFFF",
            highlightbackground="#F08C00",
            highlightthickness=2,
            bd=0,
            wraplength=400,
            justify="center",
        )
        self.result_box.pack(
            fill="both",
            expand=True,
            padx=50,
            pady=(0, 30),
            ipady=15,
        )

    @staticmethod
    def _create_button(parent, text, command):
        return tk.Button(
            parent,
            text=text,
            font=("Helvetica", 10 if text == "ENTER" else 11,
                  "bold" if text == "ENTER" else "normal"),
            fg="#F08C00",
            bg="#FFFFFF",
            activebackground="#F08C00",
            activeforeground="#FFFFFF",
            highlightbackground="#F08C00",
            highlightthickness=2,
            bd=0,
            cursor="hand2",
            command=command,
        )

    def _clear_placeholder(self, _event=None):
        if self.entry_phrase.get() == self.placeholder:
            self.entry_phrase.delete(0, tk.END)

    def _obter_frase(self):
        texto = self.entry_phrase.get().strip()
        if not texto or texto == self.placeholder:
            messagebox.showwarning(
                "Frase vazia",
                "Digite uma frase antes de escolher uma ação.",
            )
            return None
        return texto

    def _mostrar_resultado(self, texto):
        self.result_box.config(text=texto, fg="#000000")

    def processar_frase(self):
        texto = self._obter_frase()
        if texto is not None:
            self._mostrar_resultado(f"Processado: {texto}")

    def alterar_genero(self):
        texto = self._obter_frase()
        if texto is None:
            return

        genero = identifica_genero(texto)
        if genero == "indefinido":
            self._mostrar_resultado(
                "Não foi possível identificar um sujeito com gênero definido."
            )
            return

        destino = "masculino" if genero == "feminino" else "feminino"
        self._mostrar_resultado(trocar_genero(texto, destino))

    def trocar_palavras(self):
        texto = self._obter_frase()
        if texto is None:
            return

        resultado = substituir_palavra(texto)
        if not resultado["alterado"]:
            self._mostrar_resultado(
                "Nenhuma palavra com sinônimo ou antônimo cadastrado foi encontrada."
            )
            return
        self._mostrar_resultado(resultado["texto"])

    def parafrasear(self):
        texto = self._obter_frase()
        if texto is None:
            return

        resultado = substituir_palavra(texto)
        if not resultado["alterado"]:
            self._mostrar_resultado(
                "Não foi possível gerar uma paráfrase com as palavras cadastradas."
            )
            return
        self._mostrar_resultado(f"Paráfrase: {resultado['texto']}")


if __name__ == "__main__":
    root = tk.Tk()
    ModificadorFrasesGUI(root)
    root.mainloop()
