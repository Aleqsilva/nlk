import spacy
import random
import re
import unicodedata
nlp = spacy.load("pt_core_news_md")

# SINONIMOS E ANTONIMOS
SINONIMOS = {
    # Adjetivos
    "alegre": ["feliz", "contente"],
    "feliz": ["alegre", "contente"],
    "legal": ["bacana", "interessante"],
    "bacana": ["legal", "interessante"],
    "interessante": ["legal", "bacana"],
    "contente": ["alegre", "feliz"],
    "triste": ["infeliz", "sem ânimo"],
    "rápido": ["veloz", "ágil"],
    "ligeiro": ["rápido", "veloz"],
    "veloz": ["rápido", "ágil"],
    "simples": ["fácil", "elementar"],
    "fácil": ["simples", "acessível"],
    "difícil": ["exigente", "de alta complexidade"],
    "gentil": ["cortês", "amável"],
    "forte": ["resistente", "potente"],
    "jovem": ["recente", "juvenil"],
    "importante": ["relevante", "essencial"],
    "excelente": ["notável", "especial"],
    "bom": ["ótimo", "maravilhoso"],
    "ótimo": ["bom", "excelente"],
    "maravilhoso": ["bom", "excelente"],
    "comum": ["usual", "frequente"],
    "incrível": ["notável", "especial"],
    # Substantivos
    "casa": ["domicílio", "endereço", "lar"],
    "pessoa": ["ser", "alguém", "indivíduo"],
    "criança": ["menor", "infante"],
    "amigo": ["colega", "contato"],
    "aluno": ["estudante", "discente"],
    "professor": ["docente"],
    "trabalho": ["atividade", "tarefa", "função"],
    "problema": ["questão", "desafio", "dificuldade"],
    "ideia": ["opinião", "proposta", "conceito"],
    "história": ["relato", "narrativa"],
    "ajuda": ["apoio", "auxílio", "suporte"],
    "mudança": ["alteração", "transição", "transformação"],
}

ANTONIMOS = {
    "alegre": ["triste", "infeliz"],
    "feliz": ["triste", "infeliz"],
    "contente": ["triste", "infeliz"],
    "triste": ["alegre", "feliz"],
    "rápido": ["lento", "devagar"],
    "ligeiro": ["lento", "devagar"],
    "veloz": ["lento", "devagar"],
    "simples": ["complexo", "difícil"],
    "fácil": ["difícil", "complicado"],
    "difícil": ["fácil", "simples"],
    "gentil": ["grosseiro", "rude"],
    "forte": ["fraco", "débil"],
    "jovem": ["velho", "idoso"],
    "importante": ["insignificante", "irrelevante"],
    "excelente": ["medíocre", "ruim"],
    "comum": ["raro", "incomum"],
    "incrível": ["comum", "normal"],
}


def normalizar(palavra):
    """Normaliza acentos para facilitar consultas."""
    palavra = unicodedata.normalize("NFC", palavra)
    return palavra.lower()


def ajustar_maiusculas(original, substituta):
    """Preserva a capitalização básica da palavra."""
    if original.isupper():
        return substituta.upper()
    if original.istitle():
        return substituta.capitalize()
    return substituta


def substituir_palavra(texto):
    """
    Substitui aleatoriamente uma palavra por um sinônimo ou antônimo.

    A categoria da substituição é sorteada. Se ela não tiver candidatos
    no texto, a outra categoria é tentada automaticamente.
    Retorna o texto original se não houver substituição possível.
    """

    palavras = list(
        re.finditer(r"\b[\wÀ-ÿ]+\b", texto, re.UNICODE)
    )

    categorias = [
        ("sinônimo", SINONIMOS),
        ("antônimo", ANTONIMOS),
    ]
    random.shuffle(categorias)

    alvo = None
    dicionario = None

    for _, categoria in categorias:
        candidatas = [
            m for m in palavras
            if normalizar(m.group()) in categoria
            and categoria[normalizar(m.group())]
        ]
        if candidatas:
            alvo = random.choice(candidatas)
            dicionario = categoria
            break

    if alvo is None or dicionario is None:
        return {
            "texto": texto,
            "alterado": False,
            "palavra_original": None,
            "palavra_nova": None,
        }

    original = alvo.group()
    opcoes = dicionario[normalizar(original)]
    nova = ajustar_maiusculas(original, random.choice(opcoes))

    resultado = (
        texto[:alvo.start()]
        + nova
        + texto[alvo.end():]
    )

    return {
        "texto": resultado,
        "alterado": resultado != texto,
        "palavra_original": original,
        "palavra_nova": nova,
    }


# MUDANÇA DE GÊNERO

PARES = {
    "cantora": "cantor",
    "cantor": "cantora",
    "menina": "menino",
    "menino": "menina",
    "aluna": "aluno",
    "aluno": "aluna",
    "professora": "professor",
    "professor": "professora",
    "atriz": "ator",
    "ator": "atriz",
    "famosa": "famoso",
    "famoso": "famosa",
    "cansada": "cansado",
    "cansado": "cansada",
    "bonita": "bonito",
    "bonito": "bonita",
    "pequena": "pequeno",
    "pequeno": "pequena",
    "contente": "contente",
    "legal": "legal",
    "ela": "ele",
    "ele": "ela",
}

ARTIGOS = {
    "a": "o",
    "o": "a",
    "uma": "um",
    "um": "uma",
}

def preservar_maiusculas(original, nova):
    if original.isupper():
        return nova.upper()
    if original.istitle():
        return nova.capitalize()
    return nova

def identifica_morf_palavra(palavra):
    """
    Identifica a morfologia de uma palavra usando spaCy.
    Retorna o tipo de palavra (substantivo, adjetivo, etc.)
    ou None se não for reconhecida.
    """
    doc = nlp(palavra)
    if doc:
        token = doc[0]
        return token.pos_, token.dep_, token.head.text
    return None

def analisa_frase(frase):
    """
    Analisa uma frase e retorna uma lista de tuplas
    (palavra, tipo) para cada palavra reconhecida.
    """
    tokens = list(re.finditer(r"\b[\wÀ-ÿ]+\b", frase))
    resultado = []
    for m in tokens:
        palavra = m.group()
        classe_gramatical,funcao_sintatica, head  = identifica_morf_palavra(palavra)
        resultado.append((palavra, classe_gramatical, funcao_sintatica, head))
    return resultado

def identifica_genero(frase):
    """
    Identifica o gênero gramatical do primeiro sujeito definido.
    """
    for token in nlp(frase):
        if token.dep_ in {"nsubj", "nsubj:pass"}:
            generos = token.morph.get("Gender")
            if "Fem" in generos:
                return "feminino"
            if "Masc" in generos:
                return "masculino"
            palavra = token.text.lower()
            if palavra in {"ela", "menina", "aluna", "professora", "atriz"}:
                return "feminino"
            if palavra in {"ele", "menino", "aluno", "professor", "ator"}:
                return "masculino"
    return "indefinido"

def palavras_dependentes_substantivo(frase):
    """
    Retorna uma lista de palavras dependentes de um substantivo
    na frase, usando análise sintática.
    """
    doc = nlp(frase)
    dependentes = []
    for token in doc:
        if token.pos_ == "NOUN":
            dependentes_do_token = [child.text for child in token.children]
            dependentes.extend(dependentes_do_token)
    return dependentes

def trocar_genero(frase, genero_destino="masculino"):
    """
    Troca o gênero do sujeito e dos seus modificadores conhecidos.

    O sujeito precisa ser uma palavra presente em ``PARES``. O artigo
    é alterado apenas quando é dependente direto desse sujeito. Adjetivos
    são alterados quando modificam diretamente o sujeito ou quando são
    predicativos ligados ao verbo principal da oração.
    """
    if genero_destino not in ("masculino", "feminino"):
        raise ValueError("Use 'masculino' ou 'feminino'.")

    pares = PARES if genero_destino == "masculino" else {
        v: k for k, v in PARES.items()
    }

    doc = nlp(frase)

    sujeito = next(
        (
            token for token in doc
            if token.dep_ in {"nsubj", "nsubj:pass"}
            and token.text.lower() in pares
        ),
        None,
    )

    if sujeito is None:
        return frase

    alteracoes = {sujeito: pares[sujeito.text.lower()]}

    # O artigo deve ser o dependente direto do sujeito:
    # token.dep_ == "det" e token.head == sujeito.
    for dependente in sujeito.children:
        if dependente.dep_ == "det" and dependente.text.lower() in ARTIGOS:
            artigo_feminino = genero_destino == "feminino"
            artigos_femininos = {"a", "uma"}
            artigos_masculinos = {"o", "um"}
            artigo_atual = dependente.text.lower()

            if (
                artigo_feminino and artigo_atual in artigos_masculinos
            ) or (
                not artigo_feminino and artigo_atual in artigos_femininos
            ):
                if artigo_atual in {"a", "o"}:
                    alteracoes[dependente] = "a" if artigo_feminino else "o"
                else:
                    alteracoes[dependente] = (
                        "uma" if artigo_feminino else "um"
                    )

    dependentes = set(palavras_dependentes_substantivo(frase))
    dependentes.update(child.text for child in sujeito.children)

    # Adjetivos que modificam diretamente o sujeito ou são predicativos.
    for token in doc:
        palavra = token.text.lower()
        if token.pos_ != "ADJ":
            continue

        adjetivo_do_sujeito = token.head == sujeito
        adjetivo_predicativo = (
            sujeito.head == token
            and token.dep_ in {"ROOT", "acomp", "xcomp"}
        )

        if adjetivo_do_sujeito or adjetivo_predicativo:
            if palavra in pares:
                alteracoes[token] = pares[palavra]
            elif palavra in dependentes and palavra in SINONIMOS:
                alteracoes[token] = SINONIMOS[palavra][0]
            elif palavra in dependentes and palavra in ANTONIMOS:
                alteracoes[token] = ANTONIMOS[palavra][0]

    # Outros dependentes conhecidos podem receber uma substituição lexical.
    for token in sujeito.children:
        palavra = token.text.lower()
        if token in alteracoes or palavra not in dependentes:
            continue
        if palavra in SINONIMOS:
            alteracoes[token] = SINONIMOS[palavra][0]
        elif palavra in ANTONIMOS:
            alteracoes[token] = ANTONIMOS[palavra][0]

    resultado = frase
    for token, nova in sorted(
        alteracoes.items(), key=lambda item: item[0].idx, reverse=True
    ):
        nova = preservar_maiusculas(token.text, nova)
        resultado = (
            resultado[:token.idx]
            + nova
            + resultado[token.idx + len(token.text):]
        )

    return resultado

if __name__ == "__main__":
    texto = "A linda pequena olhava a linda piscina."

    status = analisa_frase(texto)
    print("Análise da frase:", status)
    print("Dependentes do substantivo 'menina':", palavras_dependentes_substantivo(texto))
    print("Gênero original:", identifica_genero(texto))

    trocar_genero_resultado = trocar_genero(texto, genero_destino="masculino" if identifica_genero(texto) == "feminino" else "feminino")
    print("Novo texto com gênero alterado:", trocar_genero_resultado)
    print("Gênero alterado:", identifica_genero(trocar_genero_resultado))

    resultado = substituir_palavra(texto)

    print("Original:", texto)
    print("Mutado:", resultado["texto"])
    print("Alterado:", resultado["alterado"])
    print(
        "Substituição:",
        resultado["palavra_original"],
        "->",
        resultado["palavra_nova"],
    )
