"""Aplicação web Streamlit para modificar frases."""

import streamlit as st

from classificador import classificar, treinar_modelos
from mutacoes import identifica_genero, substituir_palavra, trocar_genero


st.set_page_config(
    page_title="Modificador de Frases",
    page_icon="✏️",
    layout="centered",
)

if "frase_input" not in st.session_state:
    st.session_state.frase_input = ""
if "frase_pendente" in st.session_state:
    st.session_state.frase_input = st.session_state.pop("frase_pendente")


@st.cache_resource
def carregar_classificadores():
    return treinar_modelos()


def obter_resultado(texto, acao):
    """Executa a ação e retorna o texto gerado e a mensagem de exibição."""
    if acao == "Alterar gênero gramatical":
        genero = identifica_genero(texto)
        if genero == "indefinido":
            return texto, (
                "Não foi possível identificar um sujeito com gênero definido."
            )

        destino = "masculino" if genero == "feminino" else "feminino"
        gerado = trocar_genero(texto, destino)
        return gerado, gerado

    resultado = substituir_palavra(texto)
    if resultado["alterado"]:
        gerado = resultado["texto"]
        mensagem = f"Paráfrase: {gerado}" if acao == "Paráfrase" else gerado
        return gerado, mensagem

    if acao == "Paráfrase":
        return texto, "Não foi possível gerar uma paráfrase com as palavras cadastradas."
    return texto, "Nenhuma palavra com sinônimo ou antônimo cadastrado foi encontrada."


if "resultado" not in st.session_state:
    st.session_state.resultado = None
if "texto_classificado" not in st.session_state:
    st.session_state.texto_classificado = None

st.title("Modificador de Frases")
st.caption("Altere o gênero gramatical ou substitua palavras da frase.")

with st.sidebar:
    st.header("Classificação do nível")
    st.caption("Os modelos avaliam a frase inteira.")
    try:
        modelos, ranks, _ = carregar_classificadores()
    except (FileNotFoundError, ImportError) as erro:
        st.error(f"Não foi possível carregar os modelos: {erro}")
        modelos = ranks = None

with st.form("formulario_frase"):
    frase = st.text_area(
        "Digite uma frase:",
        placeholder="Ex.: A menina pequena está alegre.",
        height=120,
        key="frase_input",
    )
    acao = st.radio(
        "Escolha uma ação:",
        [
            "Alterar gênero gramatical",
            "Troca de palavras",
            "Paráfrase",
        ],
        horizontal=True,
    )
    enviar = st.form_submit_button("Processar")

if enviar:
    texto = frase.strip()
    if not texto:
        st.warning("Digite uma frase antes de escolher uma ação.")
    else:
        try:
            texto_gerado, mensagem = obter_resultado(texto, acao)
        except ValueError as erro:
            st.error(str(erro))
        except RuntimeError as erro:
            st.error(f"Não foi possível processar a frase: {erro}")
        else:
            st.session_state.frase_pendente = texto_gerado
            st.session_state.resultado = mensagem
            st.session_state.texto_classificado = texto_gerado
            st.rerun()

if st.session_state.resultado is not None:
    st.subheader("Resultado")
    st.success(st.session_state.resultado)

if modelos is not None and st.session_state.texto_classificado:
    classificacoes = classificar(
        st.session_state.texto_classificado,
        modelos,
        ranks,
    )
    with st.sidebar:
        st.divider()
        st.caption("Classificação da frase gerada")
        for nome, avaliacao in classificacoes.items():
            st.subheader(nome)
            st.write(f"**{avaliacao['rotulo']}**")
            if avaliacao["confianca"] is not None:
                st.progress(
                    avaliacao["confianca"],
                    text=f"Confiança: {avaliacao['confianca']:.1%}",
                )
