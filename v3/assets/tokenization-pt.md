# 1. Introdução

Faz pouco mais de dois anos que os grandes modelos de linguagem (LLMs) chegaram ao público geral e, para algumas pessoas, a precisão — ou ao menos a aparente precisão — de suas respostas ainda parece mágica. Mas, longe de qualquer magia, os LLMs são modelos capazes de processar e gerar texto depois de passar por etapas exaustivas de treinamento, como camadas de Transformers, retropropagação, ajuste fino e aprendizado por reforço.

No entanto, para que todo esse treinamento aconteça, uma etapa crucial, embora frequentemente negligenciada, precisa ocorrer: a **tokenização**. Ela é o primeiro passo da conversão de entradas de texto em números que as máquinas possam manipular. Para isso, modelos tokenizadores são treinados para dividir o texto em unidades menores chamadas tokens, seguindo regras específicas e construindo seus próprios dicionários desses **tokens**, também chamados vocabulários. Depois de treinado, o tokenizador pode mapear um novo texto em tokens e seus IDs (índices), procurando os trechos correspondentes no vocabulário. A Figura 1 apresenta um exemplo de uso de um tokenizador pré-treinado, neste caso, o do GPT. [1,2]

### ***Figura 1: ilustração do processo de tokenização***
<p align="center">
<img src="figures/fig1a.png" alt="Figura 1a: frase em inglês dividida em tokens coloridos; a mesma peça recebe a mesma cor." width="450">
<img src="figures/fig1b.png" alt="Figura 1b: cinco tokens mais frequentes com seus IDs e frequências. The e about aparecem três vezes; thought e vírgula, duas; wondered, uma." width="450">
</p>


> **Legenda.** Exemplo de tokenização de uma frase em inglês, mostrando o texto segmentado e os tokens mais frequentes com seus IDs. O total de tokens da frase não é igual ao número de entradas únicas do dicionário: tokens repetidos compartilham o mesmo ID. A imagem foi gerada com o tokenizador on-line do GPT for Work. Experimente seus próprios textos para compreender o processo.
> 
> **Fonte.** [GPT for Work](https://gptforwork.com/tools/tokenizer).

Para tornar essa ideia mais intuitiva, podemos pensar na tokenização como o **processo de mastigação no sistema digestivo**: assim como mastigar divide os alimentos em pedaços menores para que possam ser engolidos e digeridos pelo estômago e pelos intestinos, a tokenização divide o texto em unidades manejáveis para que as etapas seguintes do treinamento dos LLMs, como os Transformers, possam aprender com a informação ou, em outras palavras, extrair seus nutrientes.

Existem diferentes tipos e métodos de tokenização que serão examinados neste artigo. Para compreender melhor seus pontos fortes e suas limitações, propomos quatro métricas principais de avaliação:

- **Cobertura** → Até que ponto o tokenizador consegue representar qualquer entrada possível? Ele lida com palavras raras, números, emojis e textos multilíngues sem lacunas?

- **Eficiência** → Quão compacta é a codificação do texto? Ela minimiza o número de tokens por frase, equilibrando o tamanho do vocabulário e o comprimento da sequência?

- **Consistência** → Quão uniformes são os padrões de segmentação? Uma mesma palavra é sempre segmentada da mesma maneira? Existem tokens redundantes?

- **Preservação de significado** → Os tokens gerados constituem unidades de significado? O tokenizador captura relações semânticas entre palavras semelhantes?

Em síntese, obter um modelo de linguagem consistente e eficiente exige um tokenizador bem projetado. Isso demanda treinamento com um conjunto de dados suficientemente grande e diverso para assegurar um vocabulário abrangente, sem deixar fragmentos relevantes do texto sem representação. Ao mesmo tempo, o tokenizador precisa segmentar a entrada em um número razoável de tokens, evitando tanto a fragmentação excessiva quanto a redundância.

## Preparação do notebook

Esta seção instala e configura as dependências necessárias para executar o notebook. As bibliotecas abaixo são essenciais para tarefas de Processamento de Linguagem Natural (PLN), visualização de dados e tokenização de texto.

``` python
# If this is your first time running the notebook,
# you can uncomment and run the commands below to install the required package

# !pip -q install transformers==4.* sentencepiece spacy tiktoken matplotlib pandas
# !pip install numpy pandas matplotlib
# !python -m spacy download en_core_web_sm
```

### Utilitários

``` python
# Import required libraries
from typing import List
import string
import io, re, unicodedata
import numpy as np
import pandas as pd
import token
import matplotlib.pyplot as plt
from matplotlib import colors
import tokenize, textwrap as _tw
from typing import Callable, Dict, List, Iterable
from textwrap import dedent

# Function to avoid wrong lenghts in the function below
def safe_len(fn, text):
    try:
        toks = fn(text)
        return len(toks)
    except Exception:
        return None

#Function to compute the number of tokens produced by multiple tokenizers for each sentence.
def compute_token_counts(
    tokenizers: Dict[str, Callable[[str], List[str]]],
    sentences: Dict[str, str]
) -> Dict[str, List[int]]:
    counts = {name: [] for name in tokenizers}
    for _, sent in sentences.items():
        for name, fn in tokenizers.items():
            n = safe_len(fn, sent)
            counts[name].append(n if n is not None else np.nan)
    return counts

#Function to plot a grouped bar chart comparing token counts across tokenizers and sentences.
def plot_token_counts(
    counts: Dict[str, List[int]],
    labels: Iterable[str],
    title: str = "Comparing Tokenization Levels"
):
    labels = list(labels)
    x = np.arange(len(labels))
    series = list(counts.items())
    width = 0.8 / max(1, len(series))

    plt.figure(figsize=(4, 3), dpi=150)
    for i, (name, values) in enumerate(series):
        plt.bar(x + i * width, values, width, label=name)

    plt.title(title)
    plt.ylabel("Number of Tokens")
    plt.xlabel("Sentence Size")
    plt.xticks(x + (len(series) - 1) * width / 2, labels)
    plt.grid(True, linestyle="--", alpha=0.6, axis="y")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.show()

# Function to show the tokens of a text, for a specific tokenizer model
def subword_tokenizer(texts, tokenizer):
  for text in texts:
    # Return string tokens (subwords) before mapping to IDs
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    # Display outputs to inspect token strings, token IDs, and decoder round-trips.
    print(f"Text: {text}")
    print("Tokens and their vocabulary indices:")

    # Create a pandas DataFrame for table formatting
    df = pd.DataFrame({'Token': tokens, 'Token ID': token_ids})
    display(df)
    print("\n")
```

### Carregar tokenizadores (a primeira execução pode baixar modelos)


``` python
from transformers import AutoTokenizer

tok_bpe = AutoTokenizer.from_pretrained("gpt2")                 # BPE
tok_wp  = AutoTokenizer.from_pretrained("bert-base-uncased")    # WordPiece
tok_uni = AutoTokenizer.from_pretrained("google/mt5-small")     # Unigram (SentencePiece)

import spacy
nlp = spacy.load("en_core_web_sm")
```


#    
# 2. Tokenização por palavras: a alternativa mais intuitiva 

É compreensível que o conceito de tokenização evoque quase automaticamente a ideia de dividir o texto em **palavras**; afinal, é assim que estamos acostumados a ler, ao menos os falantes de inglês e das línguas românicas.

A ideia mais intuitiva e simples é dividir as frases a cada espaço em branco, processo chamado **Whitespace-Based Tokenization (WBT)**. Trata-se de uma técnica baseada em regras: segue uma regra fixa, sem parâmetros aprendíveis para otimizar a segmentação. Assim, o treinamento desses tokenizadores se concentra apenas em construir um vocabulário de palavras conhecidas e atribuir IDs únicos a elas. Em geral, define-se um tamanho máximo de vocabulário *k* e selecionam-se as *k* palavras mais frequentes do corpus de treinamento [3].

Embora simples, essa abordagem tem limitações importantes [1], começando pela **cobertura dependente do idioma**. Quando as palavras são separadas por espaços, como em inglês, português ou francês, o método consegue tokenizá-las. Entretanto, os espaços não são o paradigma de todos os sistemas de escrita. Algumas línguas, como japonês, chinês, hebraico, tailandês ou birmanês, não têm marcadores explícitos de fronteira de palavra como os espaços, tornando a WBT incapaz de tokenizar seus textos [4]. A seção 6 discute a tokenização de outros idiomas.

Outro problema está relacionado à **consistência**. Como as fronteiras dos tokens são definidas apenas pelos espaços, palavras seguidas de pontuação são tratadas como tokens inteiramente novos, como mostra o Exemplo 1 do notebook Colab. Isso adiciona ao vocabulário múltiplas entradas da mesma palavra, uma para cada variação de pontuação [2].

Além disso, o método não **preserva as relações de significado** entre palavras compostas e seus componentes. Por exemplo, não conecta "sunflower" a "sun", nem "grandfather" a "father". Essas relações precisam ser aprendidas em etapas posteriores do treinamento, com maior custo. A WBT também não reutiliza os tokens das palavras componentes: cria tokens inteiramente novos para cada palavra composta.

Esses fatores aumentam o vocabulário necessário para representar essencialmente o mesmo conjunto de palavras. Como seu tamanho é predeterminado, a presença dessas duplicatas aumenta a probabilidade de outras palavras ficarem fora dele: são as **palavras fora do vocabulário (Out-Of-Vocabulary, OOV)**. Isso reduz a **eficiência** do tokenizador, pelo dicionário maior, ou limita sua cobertura ao aumentar o número de OOVs [2].

Uma alternativa à WBT é a **Punctuation-Based Tokenization (PBT)**. Além dos espaços, esse modelo usa a pontuação das frases para separar palavras em tokens. Cada sinal é armazenado em um token separado, evitando que palavras seguidas de pontuação sejam tratadas como palavras novas, como ocorria na tokenização por espaços [1].

Embora resolva o problema das cópias com pontuação, o modelo mantém a maioria das limitações da WBT e apresenta uma nova [2]: existem situações em que a pontuação faz parte das unidades, como em e-mails, telefones, URLs ou números decimais. Não queremos que essas unidades sejam fragmentadas pela PBT, pois isso perde seu valor semântico, como mostra o Exemplo 1.

Em síntese, nenhum desses dois métodos brutos apresenta desempenho suficiente para servir como tokenizador final dos grandes modelos de linguagem atuais [5]. Ainda assim, diversos pipelines modernos usam uma segmentação inicial em palavras antes do processamento por subpalavras.

Nesses casos, é comum empregar tokenizadores como o **SpaCy** [6], que usa regras cuidadosamente construídas e exceções lexicais em lugar da simples divisão por espaços ou pontuação, oferecendo um pré-processamento mais robusto para a tokenização posterior por subpalavras.

Embora seja comum normalizar o texto convertendo as palavras para minúsculas, simplificando o vocabulário ao tratar "Cat" e "cat" como o mesmo token, o SpaCy preserva a capitalização original, apesar do aumento de memória e das entradas duplicadas. Essa escolha melhora a precisão linguística em tarefas posteriores, como reconhecimento de entidades nomeadas (NER), nas quais a capitalização pode carregar informação semântica importante, por exemplo, Apple e apple [6].

Assim, o SpaCy mantém informações contextuais que seriam perdidas com a normalização, mas permite normalizar o texto em etapas posteriores que exijam entradas sem distinção entre maiúsculas e minúsculas [6].

### Exemplo 1 — Comparação entre WBT, PBT e SpaCy 

> **Legenda.** O código compara três estratégias: WBT, PBT e o tokenizador baseado em regras do SpaCy.
> 
> - **WBT:** divide apenas pelos espaços, gerando tokens redundantes como "programming." e "programming".
> - **PBT:** separa a pontuação em tokens independentes, evitando duplicatas, mas fragmentando e-mails e números decimais.
> - **SpaCy:** usa regras linguísticas para pontuação, contrações e casos especiais, preservando unidades como "did" + "n't", "tokenization.guy@mail.com" e "$1.234,56".
> 
> Os exemplos mostram o compromisso entre simplicidade e precisão linguística.

``` python
# Function for WBT tokenization
def manual_WBT(text):
    return text.split()

# Function for PBT tokenization
def manual_PBT(text):
    tokens = []
    current_token = ""
    for char in text:
        if char.isspace() or char in string.punctuation:
            if current_token:
                tokens.append(current_token)
                current_token = ""
            if char in string.punctuation:
                tokens.append(char)
        else:
            current_token += char
    if current_token:
        tokens.append(current_token)
    return tokens
```


``` python
CASES = [
    "I love programming. Programming challenges are fun!",
    "She said she'll call when she gets home.",
    "tokenization.guy@mail.com",
    "Didn't it cost $1.234,56, did it?"
]

# Display outputs to inspect token strings
for s in CASES:
    print("Text Input:", s)
    print("WBT Output:  ", manual_WBT(s))
    print("PBT Output:  ", manual_PBT(s))
    print("SpaCy Output:",[token.text for token in nlp(s)])

    print("-" * 100)
```

    Text Input: I love programming. Programming challenges are fun!
    WBT Output:   ['I', 'love', 'programming.', 'Programming', 'challenges', 'are', 'fun!']
    PBT Output:   ['I', 'love', 'programming', '.', 'Programming', 'challenges', 'are', 'fun', '!']
    SpaCy Output: ['I', 'love', 'programming', '.', 'Programming', 'challenges', 'are', 'fun', '!']
    ----------------------------------------------------------------------------------------------------
    Text Input: She said she'll call when she gets home.
    WBT Output:   ['She', 'said', "she'll", 'call', 'when', 'she', 'gets', 'home.']
    PBT Output:   ['She', 'said', 'she', "'", 'll', 'call', 'when', 'she', 'gets', 'home', '.']
    SpaCy Output: ['She', 'said', 'she', "'ll", 'call', 'when', 'she', 'gets', 'home', '.']
    ----------------------------------------------------------------------------------------------------
    Text Input: tokenization.guy@mail.com
    WBT Output:   ['tokenization.guy@mail.com']
    PBT Output:   ['tokenization', '.', 'guy', '@', 'mail', '.', 'com']
    SpaCy Output: ['tokenization.guy@mail.com']
    ----------------------------------------------------------------------------------------------------
    Text Input: Didn't it cost $1.234,56, did it?
    WBT Output:   ["Didn't", 'it', 'cost', '$1.234,56,', 'did', 'it?']
    PBT Output:   ['Didn', "'", 't', 'it', 'cost', '$', '1', '.', '234', ',', '56', ',', 'did', 'it', '?']
    SpaCy Output: ['Did', "n't", 'it', 'cost', '$', '1.234,56', ',', 'did', 'it', '?']
    ----------------------------------------------------------------------------------------------------

# 3. Tokenização por caracteres: dividindo até a base

A lógica desse tipo de tokenizador é direta: embora uma língua possa conter milhares de palavras, elas são compostas por um conjunto limitado de caracteres.

Por exemplo, embora existam aproximadamente 170 mil palavras distintas em inglês, segundo o Oxford English Dictionary [7], qualquer texto nessa língua pode ser representado com pouco mais de uma centena de caracteres, incluindo não apenas as 26 letras, mas também dígitos, espaços, pontuação e símbolos comuns [8].

Para processar idiomas com acentos, outros alfabetos, emojis ou símbolos matemáticos, é necessário mais de uma centena de caracteres. Por isso, a tokenização por caracteres se apoia no Unicode, um sistema padronizado que atribui um ponto de código único a cada caractere dos sistemas de escrita do mundo, assim como a símbolos, pontuação e emojis [9].

Essa tokenização mapeia cada ponto de código para um único token. Portanto, o total de tokens da sequência corresponde exatamente ao número de caracteres da entrada, como ilustra o Exemplo 2.

### Exemplo 2 — Um token por ponto de código Unicode

> **Legenda.** Cada caractere, isto é, ponto de código Unicode, torna-se um token, garantindo cobertura, mas produzindo sequências mais longas.


``` python
samples = ["house", "language", "internationalization"]

for sample in samples:
    chars = list(sample)
    print(f"Word: {sample}")
    print("Characters:", chars, "| length:", len(chars))
    print("-" * 130)
```

    Word: house
    Characters: ['h', 'o', 'u', 's', 'e'] | length: 5
    ----------------------------------------------------------------------------------------------------------------------------------
    Word: language
    Characters: ['l', 'a', 'n', 'g', 'u', 'a', 'g', 'e'] | length: 8
    ----------------------------------------------------------------------------------------------------------------------------------
    Word: internationalization
    Characters: ['i', 'n', 't', 'e', 'r', 'n', 'a', 't', 'i', 'o', 'n', 'a', 'l', 'i', 'z', 'a', 't', 'i', 'o', 'n'] | length: 20
    ----------------------------------------------------------------------------------------------------------------------------------

A contrapartida é que, embora mantenha um dicionário relativamente pequeno em comparação com outros métodos — que podem ultrapassar 800 mil tokens —, ela gera sequências muito mais longas, como ilustra o Exemplo 3. Isso cria um problema de eficiência, pois exige que o modelo use significativamente mais camadas e parâmetros para capturar dependências entre os caracteres. Como resultado, o treinamento torna-se mais lento e demanda mais memória e computação [10].

### Exemplo 3 — Crescimento da sequência no nível de caracteres 
> **Legenda.** Comparam-se as contagens para amostras curtas, médias e longas. Em frases pequenas, o nível de caracteres pode parecer pouco desvantajoso; conforme o texto aumenta, suas sequências ficam muito maiores que as dos níveis de palavras e subpalavras, discutido a seguir.

``` python
# Models used as examples
tokenizers = {
    "Word-Level (SpaCy)": lambda s: [token.text for token in nlp(s)],
    "Subword-Level (WordPiece - BERT)": lambda s: tok_wp.tokenize(s),
    "Character-Level": lambda s: list(s)
}

# Sentences used as examples
sentences = {
  "Small": "Artificial intelligence is transforming the way we use language.",
  "Medium": "Natural Language Processing, also known as NLP, is an interdisciplinary field that combines techniques from linguistics, statistics, and machine learning to enable computers to understand, interpret, and generate text in a way that increasingly resembles human language.",
  "Large": "Over the past decades, advances in language models have revolutionized the field of artificial intelligence. Models based on deep architectures, such as BERT, RoBERTa, and T5, have enabled remarkable achievements in tasks such as machine translation, sentiment analysis, question answering, text summarization, and even creative language generation. These models have become fundamental tools for research, business, and education, paving the way for innovative applications in virtually every area that depends on human communication. However, ethical and social challenges also arise, such as bias in models, the privacy of data used in training, and accountability for the use of these technologies, which must be carefully considered in the future of NLP."
}
```
``` python
results = {tok_name: [] for tok_name in tokenizers.keys()}
for size, sentence in sentences.items():
    for name, fn in tokenizers.items():
        n = fn(sentence)
        if n is not None:
            results[name].append(n)

counts = compute_token_counts(tokenizers, sentences)
plot_token_counts(counts, sentences.keys(), title="Comparing Tokenization Levels")
```

<p align="center">
<img src="figures/graph1.png" alt="Gráfico original: contagem de tokens em textos curto, médio e longo para SpaCy, WordPiece BERT e caracteres. O nível de caracteres produz sequências muito maiores." width="450">
</p>

Uma das principais vantagens desse método é a ***cobertura***. Como o vocabulário é definido no nível dos caracteres, não há palavras desconhecidas (OOVs). Qualquer palavra nova pode ser representada como uma combinação de caracteres já presentes no vocabulário do modelo.

Outro aspecto importante é que a ***preservação de significado*** varia entre idiomas. Em línguas baseadas no alfabeto latino, como português ou inglês, dividir o texto em caracteres pode levar à perda de significado, pois um caractere isolado carrega pouca ou nenhuma informação semântica. Em línguas como chinês ou japonês, cada caractere pode carregar significado por si, como mostra o Exemplo 4. Nesses casos, a tokenização por caracteres tende a ser mais natural e eficaz [11].

### Exemplo 4 — Escritas alfabéticas e logográficas

> **Legenda.** Compare uma palavra alfabética inglesa com uma palavra logográfica chinesa para observar a preservação de significado.
> 
> - **Inglês: "house"** → [h, o, u, s, e]. As letras isoladas não carregam o conceito de casa; ele emerge de sua combinação.
> - **Chinês: "家"** (jiā, casa) → [家]. O caractere já representa casa ou lar, preservando significado nesse nível.

``` python
eng = "house"
zh  = "家"  # 'home/house'
print("English characters:", list(eng))
print("Chinese character:", list(zh))
```

    English characters: ['h', 'o', 'u', 's', 'e']
    Chinese character: ['家']

Outra alternativa é converter cada caractere em bytes usando UTF-8: a **tokenização por bytes**. UTF-8 (Unicode Transformation Format — 8 bit) é o padrão dominante de representação digital do texto; codifica cada caractere Unicode em um a quatro bytes, permitindo representar todos os sistemas de escrita e símbolos de forma compacta e compatível com padrões anteriores [12]. Essa abordagem reduz ainda mais o dicionário: basta armazenar os 256 valores possíveis de byte, além de alguns tokens especiais, em vez de manter uma entrada para cada caractere ou símbolo, como ilustra o Exemplo 5.

### Exemplo 5 — Bytes UTF-8: acentos usam múltiplos bytes 

> **Legenda.** O caractere "é" é dividido nos bytes C3 e A9. O vocabulário fica menor, pois não precisa de entradas separadas para cada caractere acentuado: usa suas combinações de bytes.


``` python
# Function to converting the characters to bytes
def to_hex_bytes(s: str):
    return " ".join([f"{b:02X}" for b in s.encode('utf-8')])

for w in ["cafe", "café", "fiancée", "coração"]:
    print(f"{w:10s} -> {to_hex_bytes(w)}")
```

    cafe       -> 63 61 66 65
    café       -> 63 61 66 C3 A9
    fiancée    -> 66 69 61 6E 63 C3 A9 65
    coração    -> 63 6F 72 61 C3 A7 C3 A3 6F

Mesmo assim, a tokenização por bytes conserva os problemas de ***eficiência*** e ***preservação de significado*** da tokenização por caracteres. Se dividir o texto em palavras inteiras não funciona, e dividi-lo em caracteres individuais também apresenta problemas, a resposta pode estar em uma abordagem intermediária: a **tokenização por subpalavras**, que veremos a seguir.

#
# 4. Tokenização por subpalavras: o equilíbrio do PLN moderno 

A tokenização por subpalavras tornou-se o padrão da maioria dos modelos de linguagem de ponta. Uma **subpalavra** é uma unidade textual maior que um caractere e menor que uma palavra completa, como "grass" e "hopper" em grasshopper.

Ela estabelece um equilíbrio: os métodos por palavras correm o risco de produzir vocabulários grandes demais, enquanto os métodos por caracteres são excessivamente granulares e lentos para treinar. Além disso, as subpalavras preservam melhor o ***significado***, pois muitos dos fragmentos produzidos correspondem a morfemas ou partes reconhecíveis das palavras, ajudando o modelo a acompanhar sua estrutura e sentido.

Esses métodos são **orientados por dados**: suas regras de segmentação não são predefinidas, mas aprendidas em grandes corpora a partir de padrões estatísticos de coocorrência de caracteres. Para compreender melhor as vantagens e limitações dos três níveis, podemos compará-los lado a lado na Tabela 1:

**Tabela 1 — Comparação dos níveis de tokenização**

| Métrica | Palavras | Caracteres | Subpalavras |
|---|---|---|---|
| Cobertura | Dependente do idioma: funciona com fronteiras claras de palavras; falha sem espaços. | Excelente: qualquer palavra pode ser formada por caracteres conhecidos. | Excelente: combina caracteres e subpalavras frequentes. |
| Eficiência | Baixa: vocabulários grandes. | Muito baixa: sequências longas; redes mais profundas e mais treinamento. | Alta: equilíbrio entre vocabulário e comprimento da sequência. |
| Consistência | Baixa: a pontuação pode mudar a segmentação da mesma palavra. | Excelente: tratamento uniforme de cada caractere. | Alta: reduz a redundância entre palavras semelhantes. |
| Preservação de significado | Moderada: perde relações entre palavras compostas e seus componentes. | Dependente do idioma: baixa para escritas alfabéticas, boa para logográficas, como o chinês. | Alta: algumas subpalavras se alinham a morfemas, as menores unidades de significado. |


> **Legenda.** Comparação entre palavras, caracteres e subpalavras segundo cobertura, eficiência, consistência e preservação de significado. As subpalavras equilibram o tamanho do vocabulário e o comprimento das sequências das outras abordagens.
> 
> **Fonte.** Autores.

Embora superem as abordagens por palavras e caracteres, os métodos por subpalavras ainda têm limitações: podem introduzir inconsistências e, ocasionalmente, dividir unidades semânticas significativas. As próximas seções examinam os três algoritmos mais usados — **Byte Pair Encoding (BPE), WordPiece e Unigram** —, que diferem na seleção dos tokens e na construção dos vocabulários.

##
## 4.1. Byte Pair Encoding (BPE)

Esse é o algoritmo de tokenização mais usado [13], adotado em modelos da família GPT, por exemplo, pelo tokenizador Tiktoken. Sua intuição é simples: o BPE constrói um vocabulário procurando repetidamente os pares de símbolos adjacentes mais frequentes e fundindo-os para armazená-los como novos tokens [2].

O processo funciona assim:

1. **Inicialização:** comece com um vocabulário contendo todos os caracteres básicos e símbolos especiais encontrados nos dados de treinamento.

2. **Contagem de pares:** percorra o corpus e conte todos os pares de símbolos adjacentes.

3. **Fusão:** combine o par de unidades adjacentes mais frequente em um novo token e adicione-o ao dicionário.

4. **Iteração:** repita os passos 2 e 3 até atingir o tamanho desejado do vocabulário.

Essas fusões iterativas produzem um dicionário que se adapta naturalmente aos dados: palavras frequentes como "people" acabam representadas por um único token, enquanto palavras raras são divididas em unidades menores, como mostra o Exemplo 6 [14,15].

No momento de uso, chamado inferência, o tokenizador aplica as regras de fusão aprendidas de forma gulosa, da maior fusão válida para a menor, substituindo cada trecho pelo maior token presente no vocabulário. Palavras novas ou raras recorrem a subpalavras menores e, se necessário, aos caracteres básicos. Esse comportamento proporciona ampla ***cobertura*** e sequências relativamente compactas para formas frequentes, melhorando a ***eficiência*** e a ***consistência*** entre palavras semelhantes.

As implementações diferem na codificação das fronteiras. Nos vocabulários BPE do tipo GPT, um "Ġ" no início do token indica um espaço anterior, como em "Ġlove", permitindo aprender fronteiras sem um pré-tokenizador separado. Essa convenção aparece no Exemplo 6 e explica a existência de cadeias idênticas com e sem a marca.

Uma variante bastante usada, o **BPE por bytes**, como no GPT-2 e seus sucessores, opera sobre bytes UTF-8 em lugar de pontos de código Unicode. Isso garante cobertura independente do idioma, torna o pré-processamento reversível e simples e reduz o alfabeto básico a 256 valores. A contrapartida é uma fragmentação um pouco maior de algumas palavras, além de marcas de espaço e de bytes visíveis no vocabulário, que podem surpreender quem não conhece a convenção.

### Exemplo 6 — BPE: fundir pares frequentes

> **Legenda.** Saída do GPT-2 para duas frases:
> 
> - "The old man wrote a short note to his friend." — apenas palavras comuns.
> - "The fey creature spoke with floccinaucinihilipilification of human worries" — inclui palavras raras.
> 
> As palavras comuns da primeira frase são tratadas como tokens únicos. As duas palavras raras da segunda, uma curta e outra longa, são divididas em múltiplos tokens, pois suas sequências são incomuns. "Ġ" indica espaço antes do token.
> 
> Veja a implementação passo a passo no [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/5) e no [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section5.ipynb).

``` python
# Texts used as examples
texts = ["The old man wrote a short note to his friend.","The fey creature spoke with floccinaucinihilipilification of human worries"]

# Print the tokens
subword_tokenizer(texts, tok_bpe)
```

    Text: The old man wrote a short note to his friend.
    Tokens and their vocabulary indices:

| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | The | 464 |
| 1 | Ġold | 1468 |
| 2 | Ġman | 582 |
| 3 | Ġwrote | 2630 |
| 4 | Ġa | 257 |
| 5 | Ġshort | 1790 |
| 6 | Ġnote | 3465 |
| 7 | Ġto | 284 |
| 8 | Ġhis | 465 |
| 9 | Ġfriend | 1545 |
| 10 | . | 13 |

    Text: The fey creature spoke with floccinaucinihilipilification of human worries
    Tokens and their vocabulary indices:

| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | The | 464 |
| 1 | Ġfe | 730 |
| 2 | y | 88 |
| 3 | Ġcreature | 7185 |
| 4 | Ġspoke | 5158 |
| 5 | Ġwith | 351 |
| 6 | Ġfl | 781 |
| 7 | occ | 13966 |
| 8 | in | 259 |
| 9 | auc | 14272 |
| 10 | in | 259 |
| 11 | ihil | 20898 |
| 12 | ip | 541 |
| 13 | il | 346 |
| 14 | ification | 2649 |
| 15 | Ġof | 286 |
| 16 | Ġhuman | 1692 |
| 17 | Ġworries | 18572 |


##
## 4.2. WordPiece

O WordPiece fundamenta os tokenizadores de modelos Transformer conhecidos, como **BERT, DistilBERT e Electra** [2], e surgiu em trabalhos sobre busca por voz em japonês e coreano [16]. Seu funcionamento pode ser resumido nos passos a seguir:

1. **Inicialização:** comece com um vocabulário de caracteres básicos e símbolos especiais.

2. **Pontuação dos pares:** percorra o corpus e calcule, para cada par adjacente (A, B), um escore de verossimilhança usando a fórmula:

$$
   Score(A, B) = \frac{freq(AB)}{freq(A) \cdot freq(B)}
$$

3. **Fusão:** una o par de maior escore e adicione o novo token ao dicionário.
4. **Iteração:** repita a pontuação e a fusão até o dicionário atingir um tamanho predefinido [17].

O objetivo é priorizar pares que aparecem juntos com muito mais frequência do que seria esperado por acaso. A principal diferença em relação ao BPE é, portanto, usar essa fórmula baseada em probabilidades, em vez da frequência bruta, para decidir quais pares fundir.

Em estatística, a verossimilhança quantifica quão prováveis são os dados observados sob um modelo com determinados parâmetros. Ela é uma função dos parâmetros dados os dados, e não uma probabilidade dos próprios parâmetros. Sua maximização é a ideia central da estimação por máxima verossimilhança [18].

No WordPiece, o "modelo e seus parâmetros" correspondem a um vocabulário candidato de subpalavras e às segmentações que ele permite. Em cada iteração, pergunta-se se fundir um par adjacente **A B** aumentaria a verossimilhança do corpus sob esse modelo de tokenização. Na prática, usa-se uma aproximação que favorece pares cuja frequência conjunta supera a esperada a partir das frequências individuais.

Nessa pontuação, **a ordem importa**: o escore de "AB" geralmente difere do de "BA", assim como "me" tem uma chance diferente de aparecer no texto em comparação com "em".

Essa construção orientada por verossimilhança produz um dicionário adaptado aos dados: sequências comuns de vários caracteres, como radicais e afixos, tendem a virar tokens únicos, enquanto palavras raras ou idiossincráticas são divididas em partes menores, como ilustra o Exemplo 7.

Na inferência, o WordPiece segmenta cada palavra na sequência mais provável de subpalavras sob o vocabulário aprendido. Implementações da família BERT normalmente marcam subpalavras não iniciais com um prefixo de continuação, como "##ing", e usam um pré-tokenizador de palavras para tratar espaços e pontuação, preservando a consistência entre contextos.

### Exemplo 7 — WordPiece: fusões por verossimilhança 

> **Legenda.** Saída do BERT para as mesmas duas frases:
> 
> - "The old man wrote a short note to his friend."
> - "The fey creature spoke with floccinaucinihilipilification of human worries"
> 
> Observa-se a relação entre raridade e quantidade de tokens. O prefixo "##" marca tokens que começam no meio de uma palavra segmentada.
> 
> Veja o [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/6) e o [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section6.ipynb).

``` python
# Texts used as examples
texts = ["The old man wrote a short note to his friend.","The fey creature spoke with floccinaucinihilipilification of human worries"]

# Prints the tokens
subword_tokenizer(texts, tok_wp)
```

    Text: The old man wrote a short note to his friend.
    Tokens and their vocabulary indices:

| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | the | 1996 |
| 1 | old | 2214 |
| 2 | man | 2158 |
| 3 | wrote | 2626 |
| 4 | a | 1037 |
| 5 | short | 2460 |
| 6 | note | 3602 |
| 7 | to | 2000 |
| 8 | his | 2010 |
| 9 | friend | 2767 |
| 10 | . | 1012 |

    Text: The fey creature spoke with floccinaucinihilipilification of human worries
    Tokens and their vocabulary indices:
    
| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | the | 1996 |
| 1 | fey | 23864 |
| 2 | creature | 6492 |
| 3 | spoke | 3764 |
| 4 | with | 2007 |
| 5 | fl | 13109 |
| 6 | ##oc | 10085 |
| 7 | ##cina | 28748 |
| 8 | ##uc | 14194 |
| 9 | ##ini | 5498 |
| 10 | ##hil | 19466 |
| 11 | ##ip | 11514 |
| 12 | ##ili | 18622 |
| 13 | ##fication | 10803 |
| 14 | of | 1997 |
| 15 | human | 2529 |
| 16 | worries | 15508 |


##
## 4.3. Unigram 

O Unigram é um método por subpalavras cujo dicionário, diferentemente de abordagens puramente heurísticas como BPE, é construído sobre bases probabilísticas, supondo cada subpalavra independente das demais. Seu objetivo principal é **identificar um conjunto de subpalavras que minimize a função de perda global** [19]. Ele funciona assim:

1. **Inicialização:** comece com um grande vocabulário candidato $V_0$, contendo os caracteres básicos e subpalavras plausíveis.

2. **Estimação de probabilidades:** estime $P(t)$ para cada token $t \in V$.
    
$$
   P(t) = \frac{\text{number of times } t \text{ appears in the tokenizations}}{\text{total number of tokens in the tokenizations}}
$$

3. **Segmentação:** para cada palavra, calcule as segmentações possíveis usando $V$ e escolha a mais provável sob o modelo, geralmente:

$$
   P(\mathbf{w}) = P(t_1) \cdot P(t_2) \cdot \ldots \cdot P(t_n)
$$

4. **Cálculo da perda:** calcule a verossimilhança logarítmica negativa (NLL) do corpus. Para cada token, estime o aumento da NLL caso ele seja removido.

$$
   𝓛 = -\sum_{w \in \text{corpus}} \text{freq}(w) \cdot \log(P(w))
$$

5. **Poda:** remova a fração inferior de tokens (p%), cuja remoção menos prejudica a verossimilhança, preservando os caracteres básicos.

6. **Iteração:** reestime as probabilidades com o dicionário podado. Repita o processo até o dicionário atingir o tamanho desejado.

Ao contrário de BPE e WordPiece, que começam com um dicionário mínimo e o expandem, o Unigram adota a estratégia inversa: começa com um dicionário grande e o reduz até um tamanho predefinido. O dicionário inicial pode ser obtido por segmentação preliminar ou pela extração das sequências mais frequentes do corpus para gerar candidatos abrangentes [20]. Essa última abordagem é chamada SentencePiece e será discutida na seção 6.

A redução é iterativa e orientada por uma métrica de perda que avalia o dicionário atual no corpus. Para cada token, estima-se o impacto potencial de sua remoção. Tokens cuja exclusão aumenta pouco a perda são menos relevantes e candidatos à eliminação. Para manter a eficiência computacional, não se remove um token por vez: em cada iteração, elimina-se simultaneamente uma fração dos menos relevantes, normalmente entre 10% e 20%.

O procedimento se repete até o dicionário atingir o tamanho predefinido. Uma restrição fundamental é preservar os caracteres básicos, como letras individuais, garantindo cobertura e permitindo reconstruir palavras com o dicionário restante. Assim como os outros dois métodos por subpalavras, o Unigram apresenta bom desempenho em consistência, eficiência e preservação de significado.

A essência do Unigram está na interação entre avaliação da perda e eliminação de tokens, ligada à maneira como o próprio modelo segmenta o texto. Esse refinamento probabilístico e iterativo permite construir vocabulários de ampla cobertura, eficientes em armazenamento e computação. O Exemplo 8 mostra o algoritmo em ação.

### Exemplo 8 — Unigram: poda por verossimilhança 

> **Legenda.** Saída do tokenizador T5 para as mesmas duas frases, exibindo comportamento semelhante ao dos anteriores. Muitos tokens começam com "▁", uma codificação de espaço: a marca indica um espaço antes do token. Por consistência, ela também é inserida por padrão no primeiro token da entrada.
> 
> Veja o [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/7) e o [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section7.ipynb).


``` python
# Texts used as examples
texts = ["The old man wrote a short note to his friend.","The fey creature spoke with floccinaucinihilipilification of human worries"]

# Prints the tokens
subword_tokenizer(texts, tok_uni)
```

    Text: The old man wrote a short note to his friend.
    Tokens and their vocabulary indices:

| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | __The | 486 |
| 1 | __old | 6801 |
| 2 | __man | 674 |
| 3 | __wrote | 17564 |
| 4 | __ | 259 |
| 5 | a | 262 |
| 6 | __short | 5700 |
| 7 | __note | 16932 |
| 8 | __to | 288 |
| 9 | __his | 1638 |
| 10 | __friend | 22163 |
| 11 | . | 260 |

    Text: The fey creature spoke with floccinaucinihilipilification of human worries
    Tokens and their vocabulary indices:
    
| **#** | **Token** | **Token ID** |
|-------|------------|--------------|
| 0 | __The | 486 |
| 1 | __ | 259 |
| 2 | fey | 158732 |
| 3 | __c | 317 |
| 4 | reature | 180344 |
| 5 | __ | 259 |
| 6 | spoke | 62434 |
| 7 | __with | 514 |
| 8 | __flo | 50594 |
| 9 | __c | 297 |
| 10 | cina | 19037 |
| 11 | uci | 46981 |
| 12 | nihil | 72735 |
| 13 | i | 266 |
| 14 | pil | 10287 |
| 15 | ification | 18870 |
| 16 | __of | 304 |
| 17 | __human | 6910 |
| 18 | __wor | 51234 |
| 19 | ries | 6033 |

#
# 5. Por que modelos têm dificuldade com letras e soletração 

As mesmas vantagens que tornam as subpalavras eficazes para preservar significado trazem uma contrapartida importante: os modelos não operam verdadeiramente no nível das letras individuais.

A tokenização por subpalavras é como construir uma parede com tijolos prontos: cada tijolo representa um token, otimizado para significado e eficiência. O modelo empilha esses tijolos para formar frases coerentes, mas não consegue olhar dentro de um tijolo para ver cada letra. Em outras palavras, aprende e manipula fragmentos semânticos, enquanto os detalhes finos dos caracteres permanecem ocultos.

Um exemplo conhecido na internet ilustra essa limitação: quando se pergunta quantas vezes a letra r aparece em strawberry, modelos de linguagem frequentemente erram a resposta, como mostra a Figura 2.

### ***Figura 2: ChatGPT 4o contando letras em strawberry***
<p align="center">
  <img src="figures/fig2.png" 
       alt="Figura 2: captura histórica do ChatGPT 4o respondendo incorretamente que strawberry contém duas letras r." 
       width="450">
</p>

> **Fonte.** GPT 4o.

Isso ocorre porque originalmente os modelos não são explicitamente treinados para contagem sistemática e porque as palavras são tokenizadas em partes maiores, em vez de letras individuais, dificultando o uso espontâneo dessa técnica.

Versões e atualizações recentes do GPT e de outros modelos tratam essa fraqueza por meio de ajuste fino, etapa posterior do treinamento, com demonstrações passo a passo, como na Figura 3. Em tarefas como soletrar e contar letras, o modelo pode explicitar cada letra, melhorando sua chance de chegar à resposta correta.

### ***Figura 3: demonstração de contagem de letras no ChatGPT 4o***

<p align="center">
  <img src="figures/fig3.png" 
       alt="Figura 3: captura histórica do ChatGPT 4o explicitando as letras de blueberries e corrigindo sua contagem de e para três." 
       width="550">
</p>

> **Fonte.** GPT 4o.

Embora esteja sendo tratada, essa limitação mostra como a tokenização pode restringir um LLM, tornando difíceis para o modelo tarefas simples para humanos.

#
# 6. Tokenização de diferentes idiomas

A tecnologia de modelos de linguagem foi desenvolvida inicialmente com foco principal no inglês, ficando bastante otimizada para essa língua, mas menos adequada a outras, especialmente às que usam alfabetos e sistemas de escrita distintos.

Por exemplo, diz-se que o BERT, que usa WordPiece, possui vocabulário multilíngue; entretanto, mais de 70% dele é composto de tokens latinos, com queda acentuada de desempenho em idiomas morfologicamente ricos, como georgiano e bengali, ou de poucos recursos, como birmanês [21].

Uma forma de avaliar um tokenizador é analisar o número médio de subpalavras em que cada palavra é dividida, chamado **fertilidade**. Idealmente, a maioria das palavras seria representada por um único token, com fertilidade média próxima de 1.

A Figura 4 revela um desafio para determinados idiomas. Enquanto a maioria das palavras em inglês (en) é preservada, idiomas como birmanês (my) apresentam uma cauda longa na distribuição: muitas palavras são fragmentadas em numerosas subpalavras, sugerindo baixa eficiência de tokenização.

### ***Figura 4: distribuição do número de subpalavras por palavra em diferentes idiomas***

<p align="center">
  <img src="figures/fig4.png" 
       alt="Figura 4: distribuição do número de subpalavras por palavra em inglês, russo, árabe, bengali, georgiano e birmanês; a fragmentação é maior nos dois últimos." 
       width="450">
</p>

> **Legenda.** Eficiência do tokenizador em seis idiomas: inglês (en), russo (ru), árabe (ar), bengali (bn), georgiano (ka) e birmanês (my). Contraste entre idiomas em que a maioria das palavras permanece inteira, como en e ru, e os de maior fragmentação, especialmente my e ka, com possíveis impactos no desempenho.
> 
> **Fonte.** WANG, 2021 [22].

Embora a compressão, isto é, produzir menos tokens, seja uma métrica útil, a qualidade também depende do alinhamento dos segmentos com estruturas morfológicas e das escolhas de pré-tokenização [23].

Avaliações multilíngues recentes mostram que a ineficiência da tokenização prejudica sistematicamente idiomas morfologicamente complexos e de poucos recursos: a acurácia cai com o aumento da fertilidade; por outro lado, um alinhamento melhor entre tokens e unidades linguísticas reduz esse efeito [24]. Isso reforça a necessidade de melhorar estratégias para outros idiomas, especialmente os morfologicamente ricos ou de poucos recursos, reduzindo desvantagens estruturais e promovendo desempenho mais equitativo.

##
## 6.1. Pré-tokenização e SentencePiece

A maioria dos métodos tradicionais por subpalavras, como BPE, Unigram e WordPiece, exige pré-segmentação em palavras antes da construção do vocabulário. Em inglês e na maioria das línguas latinas, por exemplo, o spaCy [6] trata fronteiras e casos especiais de pontuação, contrações, e-mails e URLs discutidos na seção 2.

Como discutido naquela seção, alguns idiomas não marcam fronteiras por espaços ou apresentam morfologia rica e regras sensíveis ao contexto. São então necessários pré-tokenizadores específicos, como Jieba para chinês [25], Kuromoji para japonês [26] e Farasa para árabe [27].

Esses tokenizadores incorporam características linguísticas específicas, como a morfologia flexional e a escrita cursiva do árabe [28]. Para escritas índicas, uma alternativa prática é a tokenização por sílaba ortográfica, que agrupa caracteres escritos como um só bloco, por exemplo, consoante e sinal vocálico [29]. Essas abordagens reduzem a segmentação excessiva e produzem unidades mais estáveis e significativas [28,29].

Entretanto, depender de diversos pré-tokenizadores se torna problemático em cenários multilíngues: cada ferramenta introduz convenções e erros próprios, potencialmente gerando inconsistências nos tokens. Integrá-las em um único pipeline também aumenta a complexidade e o custo de manutenção, dificultando a expansão para dezenas de idiomas.

Para superar as limitações de pré-tokenizadores específicos, foram desenvolvidas ferramentas como o **SentencePiece**. Apresentado em 2018 por Kudo e Richardson [30], ele trabalha diretamente com texto bruto, sem exigir uma segmentação inicial em palavras.

O SentencePiece trata as frases como sequências de caracteres Unicode, cuja versão mais recente suporta mais de 150 mil caracteres: diferentes alfabetos, inclusive de línguas indígenas americanas, além de símbolos musicais, matemáticos e Braille. Isso oferece flexibilidade para trabalhar com textos multilíngues [9].

Depois dessa conversão em pontos de código, como no nível de caracteres da seção 3, aplica-se BPE ou Unigram para construir o vocabulário. Em síntese, o SentencePiece pode ser visto como um híbrido entre caracteres e subpalavras, pois lida com cada caractere Unicode e constrói unidades frequentes de subpalavras [30].

Essa estrutura torna o SentencePiece **independente do idioma**: o algoritmo não depende de regras ou conhecimento linguístico específicos. Embora o artigo de Kudo e Richardson explique essas vantagens e outras características, o algoritmo não resolve todas as situações [30].

##
## 6.2. Generalidade × acurácia

O SentencePiece oferece vantagens de engenharia — pipeline único, ausência de regras específicas e cobertura robusta de texto Unicode bruto —, mas não é universalmente ótimo quando a prioridade é a acurácia.

Um padrão consistente na literatura é que tokenizadores informados linguisticamente podem superar os puramente estatísticos e independentes de idioma em cenários de poucos recursos e morfologia rica.

Para idiomas aglutinativos, como o turco, a Redução de Vocabulário Linguisticamente Motivada (LMVR) melhora a tradução em relação ao BPE, respeitando fronteiras de morfemas e reduzindo cortes prejudiciais. Para escritas índicas, a tokenização por sílaba ortográfica agrupa blocos escritos, semelhantes a aksharas, e supera abordagens por palavras, caracteres ou morfemas quando há poucos dados paralelos, pois suas unidades se alinham melhor à escrita. Vantagens semelhantes foram relatadas em outras famílias morfologicamente ricas e línguas polissintéticas [31].

Em cenários monolíngues com muitos recursos, esses ganhos tendem a diminuir. Com dados abundantes, modelos monolíngues com vocabulário ajustado ao idioma normalmente igualam ou superam os multilíngues, e as diferenças entre algoritmos importam menos quando a granularidade média é baixa, cerca de 1 a 1,5 subpalavra por palavra. Ainda assim, o desempenho depende do projeto completo — pré-tokenização, construção do vocabulário e estratégia de inferência —, e não apenas da compressão [32].

O SentencePiece continua sendo uma opção forte para escala e portabilidade, especialmente em pipelines multilíngues. Porém, se a acurácia em um idioma específico for prioritária, sobretudo com morfologia rica, escrita sem espaços ou poucos dados, tokenizadores que alinham tokens a morfemas ou unidades ortográficas têm vantagens documentadas. A escolha envolve generalidade operacional e fidelidade linguística: quanto mais a tarefa exige segmentação fiel, mais vale trocar alguma generalidade por um tokenizador adaptado à língua.
#
# 7. Tokenização da matemática

Um primeiro ponto importante é entender que os LLMs não sabem matemática. Quando solicitados a calcular, por exemplo, "Quanto é 1+1?", apenas predizem o próximo token mais provável, sem serem dotados de raciocínio matemático. Seus erros não são tão diretos quanto os humanos: mesmo quando as pessoas erram, existe lógica por trás da resposta; para os LLMs, o princípio é a continuação mais comum de "1+1" nos dados de treinamento.

Essa limitação suscita questões sobre formas potencialmente mais eficientes de os LLMs interpretarem equações complexas e produzirem respostas mais precisas.

##
## 7.1. Direção da tokenização

Os modelos usam estratégias diferentes para tokenizar números. PaLM, LLaMa e Mistral, por exemplo, usam dígitos individuais, enquanto GPT-3.5 e GPT-4 têm tokens específicos para números de um a três dígitos [13]. Além disso, a direção da tokenização, isto é, qual parte do número é tokenizada primeiro, tem grande impacto no desempenho aritmético.

A forma padrão é da **esquerda para a direita (L2R)**, seguindo a escrita em inglês e nas línguas românicas. Existe também a tokenização da **direita para a esquerda (R2L)**, mais próxima da maneira como humanos fazem aritmética no sistema indo-arábico. A Figura 5 e o Exemplo 9 ilustram as diferenças.

### ***Figura 5: tokenização da esquerda para a direita (L2R) e da direita para a esquerda (R2L)***

<p align="center">
  <img src="figures/fig5.png" 
       alt="Figura 5: comparação do agrupamento de dígitos L2R e R2L para a soma de 8302080 e 3529456, com resultado 11831536." 
       width="450">
</p>

> **Legenda.** Comparação visual entre tokenização da esquerda para a direita (L2R) e da direita para a esquerda (R2L).
> 
> **Fonte.** SINGH, 2024 [13].

Um problema da L2R, especialmente ao dividir números em grupos de três dígitos, aparece quando o resultado tem quantidade de dígitos diferente da dos operandos: o **descompasso de comprimento (length mismatch)**, que pode causar erros. A R2L alinha melhor os grupos ao valor posicional — unidades, centenas, milhares —, melhorando a capacidade do modelo de executar operações corretamente.

Em "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs" [13], A. K. Singh e DJ Strouse compararam o desempenho de R2L, induzida por vírgulas, e L2R no GPT-3.5, que usa BPE. A acurácia foi de 75,6% com L2R e 97,8% com R2L, um ganho superior a 20% sobre o resultado padrão.

Assim, a tokenização exerce papel importante nas capacidades de raciocínio numérico dos LLMs, e os esquemas de tokenização de números merecem atenção para evitar quedas de desempenho e erros de cálculo.

### Exemplo 9 — Números: intuição de L2R e R2L

> **Legenda.** O código demonstra L2R e R2L, usando vírgulas para induzir R2L. A divisão dos números em tokens a partir de cada direção mostra como a ordem afeta a representação numérica, como na Figura 5.


``` python
# Examples used, with commas to force the R2L tokenization
l2r_text = "11831536"         # L2R — no commas
r2l_text = "11,831,536"       # R2L — commas added to induce R2l

# Tokenization
l2r_tokens = tok_uni.tokenize(l2r_text)
r2l_tokens = tok_uni.tokenize(r2l_text)

print("L2R (no commas):")
print(l2r_tokens)
print("\nR2L (with commas):")
print(r2l_tokens)
```

    L2R (no commas):
    ['▁', '1183', '1536']

    R2L (with commas):
    ['▁11,', '831', ',', '536']
##
## 7.2. Equações e símbolos complexos 

Equações complexas aparecem com frequência em computação e em muitas outras áreas, de modo que o modelo precisa tokenizá-las. Alguns tokenizadores incluem símbolos matemáticos no dicionário, mas outros não contêm símbolos raros. Em alguns casos, os bytes que compõem o símbolo fazem parte do dicionário, e o tokenizador usa esses bytes, como mostra o Exemplo 10.

### Exemplo 10 — Símbolos no vocabulário

> **Legenda.** Modelos tokenizando equações. Nos exemplos, T5 reconhece todos os símbolos; BERT não tokeniza alguns, ausentes do vocabulário. GPT-2 usa combinações de bytes, como:
> 
> - ∫ = âĪ
> - π = ÏĢ
> - ϕ = Ïķ
> 
> As diferenças decorrem do corpus de treinamento de cada modelo, em que alguns símbolos raros podem não aparecer.

``` python
# Math equations used as examples
CASES = [
    "∫2π∫π∫rsin(ϕ)",
    "e^(i*π) + 1 = 0",
    "H(X) = -sum( P(xi) * log2(P(xi))"
]

# Output for each tokenizer
for s in CASES:
    print("Text Input:", s)
    print("GPT2 Output:  ", tok_bpe.tokenize(s))
    print("BERT Output:  ", tok_wp.tokenize(s))
    print("T5 Output:   ", tok_uni.tokenize(s))

    print("-" * 100)
```

    Text Input: ∫2π∫π∫rsin(ϕ)
    GPT2 Output:   ['âĪ', '«', '2', 'ÏĢ', 'âĪ', '«', 'ÏĢ', 'âĪ', '«', 'rs', 'in', '(', 'Ï', 'ķ', ')']
    BERT Output:   ['[UNK]', '(', '[UNK]', ')']
    T5 Output:    ['▁', '∫', '2', 'π', '∫', 'π', '∫', 'r', 'sin', '(', 'φ', ')']
    ----------------------------------------------------------------------------------------------------
    Text Input: e^(i*π) + 1 = 0
    GPT2 Output:   ['e', '^', '(', 'i', '*', 'ÏĢ', ')', 'Ġ+', 'Ġ1', 'Ġ=', 'Ġ0']
    BERT Output:   ['e', '^', '(', 'i', '*', 'π', ')', '+', '1', '=', '0']
    T5 Output:    ['▁', 'e', '^', '(', 'i', '*', 'π', ')', '▁+', '▁1', '▁', '=', '▁0']
    ----------------------------------------------------------------------------------------------------
    Text Input: H(X) = -sum( P(xi) * log2(P(xi))
    GPT2 Output:   ['H', '(', 'X', ')', 'Ġ=', 'Ġ-', 'sum', '(', 'ĠP', '(', 'xi', ')', 'Ġ*', 'Ġlog', '2', '(', 'P', '(', 'xi', '))']
    BERT Output:   ['h', '(', 'x', ')', '=', '-', 'sum', '(', 'p', '(', 'xi', ')', '*', 'log', '##2', '(', 'p', '(', 'xi', ')', ')']
    T5 Output:    ['▁H', '(', 'X', ')', '▁', '=', '▁', '-', 'sum', '(', '▁P', '(', 'xi', ')', '▁*', '▁log', '2(', 'P', '(', 'xi', '))']
    ----------------------------------------------------------------------------------------------------

Outra possibilidade é usar representações em **LaTeX**. No Exemplo 11, modelos que não conseguiram tokenizar a equação conseguem lidar com sua representação em LaTeX, provavelmente porque encontraram essas sequências no treinamento. Como o LaTeX carrega estrutura semântica e é composto de sequências frequentes e estáveis, torna-se mais fácil tokenizá-lo.

### Exemplo 11 — LaTeX como ponte de tokenização

> **Legenda.** Quando símbolos são mal segmentados, o LaTeX frequentemente usa subpalavras ASCII familiares que os tokenizadores conseguem tratar.

``` python
# Math equations used as examples
CASES = [
    "$$\int 2\pi \int r \sin(\phi)$$",
    "$$e^{i\pi} + 1 = 0$$",
    "$$H(X) = -\sum_{i=1}^{n}P(x_i)\log_2P(x_i)$$"
]

# Outputs for each tokenizer
for s in CASES:
    print("Text Input:", s)
    print("GPT2 Output:  ", tok_bpe.tokenize(s))
    print("BERT Output:  ", tok_wp.tokenize(s))
    print("T5 Output:   ", tok_uni.tokenize(s))

    print("-" * 100)
```

    Text Input: $$\int 2\pi \int r \sin(\phi)$$
    GPT2 Output:   ['$$', '\\', 'int', 'Ġ2', '\\', 'pi', 'Ġ\\', 'int', 'Ġr', 'Ġ\\', 'sin', '(\\', 'phi', ')', '$$']
    BERT Output:   ['$', '$', '\\', 'int', '2', '\\', 'pi', '\\', 'int', 'r', '\\', 'sin', '(', '\\', 'phi', ')', '$', '$']
    T5 Output:    ['▁$$', '\\', 'int', '▁2', '\\', 'pi', '▁', '\\', 'int', '▁', 'r', '▁', '\\', 'sin', '(\\', 'phi', ')', '$$']
    ----------------------------------------------------------------------------------------------------
    Text Input: $$e^{i\pi} + 1 = 0$$
    GPT2 Output:   ['$$', 'e', '^{', 'i', '\\', 'pi', '}', 'Ġ+', 'Ġ1', 'Ġ=', 'Ġ0', '$$']
    BERT Output:   ['$', '$', 'e', '^', '{', 'i', '\\', 'pi', '}', '+', '1', '=', '0', '$', '$']
    T5 Output:    ['▁$$', 'e', '^{', 'i', '\\', 'pi', '}', '▁+', '▁1', '▁', '=', '▁0', '$$']
    ----------------------------------------------------------------------------------------------------
    Text Input: $$H(X) = -\sum_{i=1}^{n}P(x_i)\log_2P(x_i)$$
    GPT2 Output:   ['$$', 'H', '(', 'X', ')', 'Ġ=', 'Ġ-', '\\', 'sum', '_{', 'i', '=', '1', '}', '^{', 'n', '}', 'P', '(', 'x', '_', 'i', ')\\', 'log', '_', '2', 'P', '(', 'x', '_', 'i', ')', '$$']
    BERT Output:   ['$', '$', 'h', '(', 'x', ')', '=', '-', '\\', 'sum', '_', '{', 'i', '=', '1', '}', '^', '{', 'n', '}', 'p', '(', 'x', '_', 'i', ')', '\\', 'log', '_', '2', '##p', '(', 'x', '_', 'i', ')', '$', '$']
    T5 Output:    ['▁$$', 'H', '(', 'X', ')', '▁', '=', '▁', '-', '\\', 'sum', '_{', 'i', '=1', '}^{', 'n', '}', 'P', '(', 'x', '_', 'i', ')\\', 'log', '_2', 'P', '(', 'x', '_', 'i', ')', '$$']
    ----------------------------------------------------------------------------------------------------

Outra abordagem possível é tratar cada símbolo matemático como um token separado, evitando sua divisão em múltiplos tokens ou bytes e reduzindo ruído de segmentação. Porém, o vocabulário precisa incluir explicitamente os símbolos; caso contrário, caracteres raros ou compostos, como "≤", "≠" e "≈", ainda podem ser fragmentados ou normalizados em sequências mais longas. Na prática, muitos tokenizadores usam esquemas híbridos: símbolos para operadores e subpalavras para números e texto [33].

#
# 8. Tokenização de linguagens de programação

A tokenização de linguagens de programação segue uma lógica diferente da linguagem natural. Os tokens são definidos por regras sintáticas e gramaticais estritas da especificação da linguagem. O objetivo é permitir que analisadores e compiladores compreendam a estrutura do código sem ambiguidade.

##
## 8.1. Como o código é tokenizado

Em programação, a tokenização é geralmente chamada **análise léxica**, a primeira fase de um compilador. O analisador léxico, ou **lexer**, lê a sequência bruta de caracteres do código-fonte, agrupa-os em lexemas e produz uma sequência de tokens. Vejamos algumas definições [34,35].

- **token:** categoria abstrata, como *IF*, *IDENTIFIER* ou *NUMBER*. Pode carregar um atributo, como o valor numérico de uma constante.
- **padrão:** regra que define quais sequências pertencem a um token. Por exemplo, *IDENTIFIER* pode corresponder a "letra seguida de zero ou mais letras ou dígitos"; *IF* corresponde aos caracteres literais `if`.
- **lexema:** sequência concreta de caracteres que corresponde a um padrão. Em `x = 42`, os lexemas são *x*, um *IDENTIFIER*, e *42*, um *NUMBER*.

Categorias comuns incluem **palavras-chave**, como *if*, *while* e *return*; **identificadores**, como nomes de variáveis e funções; **operadores**, como `+`, `=` e `==`; **literais**, como números, strings e booleanos; **delimitadores**, como `(`, `)`, `{`, `}` e `;`; e **espaços/indentação**, cujo tratamento depende da linguagem.

Enquanto a tokenização da linguagem humana equilibra eficiência e significado, a tokenização de programação segue regras da gramática e produz um fluxo sem ambiguidades para o parser. Para ilustrar a distinção, o Exemplo 12 compara os tokens léxicos do tokenizador do Python com as subpalavras do BPE do GPT-2.


### Exemplo 12 — Tokens léxicos e subpalavras de PLN 

> **Legenda.** Tokenização do GPT-2 aplicada a código Python. Treinado em linguagem natural, ele trata o código como texto, dividindo-o em subpalavras como "Ġi" e "Ġrange", em vez de unidades sintáticas, como palavras-chave, identificadores e operadores.


``` python
# Code snippet used as example
code_snippet = dedent('''\
for i in range(3):
    # Display outputs to inspect token strings, token IDs, and decoder round-trips.
    print(i)
''')

tokens = tok_bpe.tokenize(code_snippet)
print("Code snippet tokens:", tokens)
```

    Code snippet tokens: ['for', 'Ġi', 'Ġin', 'Ġrange', '(', '3', '):', 'Ċ', 'Ġ', 'Ġ', 'Ġ', 'Ġ#', 'ĠDisplay', 'Ġoutputs', 'Ġto', 'Ġinspect', 'Ġtoken', 'Ġstrings', ',', 'Ġtoken', 'ĠIDs', ',', 'Ġand', 'Ġdec', 'oder', 'Ġround', '-', 'tri', 'ps', '.', 'Ċ', 'Ġ', 'Ġ', 'Ġ', 'Ġprint', '(', 'i', ')', 'Ċ']

> **Legenda.** Função utilitária que usa o módulo tokenize do Python para converter código em tokens, exibindo tipo, texto e posições inicial e final, além de um resumo compacto do fluxo.

``` python
# Utility for pretty-printing tokens/ids; makes teaching outputs readable.
def show_tokens(code: str):
    # Tokenize `code` and print (index, type_name, string, start_pos, end_pos).
    # Also prints a compact one-line summary of the token stream.
    print("Source code:\n" + "-"*40)
    print(code)
    print("-"*40 + "\n")

    # Prepare bytes for tokenize.tokenize
    b = io.BytesIO(code.encode("utf-8"))
    tokgen = tokenize.tokenize(b.readline)

    items = []
    compact = []
    idx = 0
    for tok in tokgen:
        # The ENCODING and NL tokens are part of the stream, but can skip ENCODING
        if tok.type == tokenize.ENCODING:
            continue

        # Build human-readable token type name
        type_name = token.tok_name.get(tok.type, str(tok.type))
        items.append((idx, type_name, tok.string, tok.start, tok.end))
        compact.append(f"[{type_name}:{tok.string}]")
        idx += 1

    # Display outputs to inspect token strings, token IDs, and decoder round-trips.
    print("Detailed token stream:\n(index) TYPE\tSTRING\t\t(start)->(end)")
    for i, tname, s, start, end in items:
        st = f"{start[0]}:{start[1]}"
        en = f"{end[0]}:{end[1]}"
        display_s = s.replace("\n", "\\n")

        print(f"({i:>3}) {tname:<10}\t{display_s:<16}\t({st})->({en})")

    print("\nCompact summary:")
    print(" ".join(compact))

code_snippet = dedent('''\
for i in range(3):
    # Display outputs to inspect token strings, token IDs
    print(i)
''')

show_tokens(code_snippet)
```

    Source code:
    ----------------------------------------
    for i in range(3):
        # Display outputs to inspect token strings, token IDs, and decoder round-trips.
        print(i)

    ----------------------------------------

    Detailed token stream:
    (index) TYPE	STRING		(start)->(end)
    (  0) NAME      	for             	(1:0)->(1:3)
    (  1) NAME      	i               	(1:4)->(1:5)
    (  2) NAME      	in              	(1:6)->(1:8)
    (  3) NAME      	range           	(1:9)->(1:14)
    (  4) OP        	(               	(1:14)->(1:15)
    (  5) NUMBER    	3               	(1:15)->(1:16)
    (  6) OP        	)               	(1:16)->(1:17)
    (  7) OP        	:               	(1:17)->(1:18)
    (  8) NEWLINE   	\n              	(1:18)->(1:19)
    (  9) COMMENT   	# Display outputs to inspect token strings, token IDs, and decoder round-trips.	(2:4)->(2:83)
    ( 10) NL        	\n              	(2:83)->(2:84)
    ( 11) INDENT    	                	(3:0)->(3:4)
    ( 12) NAME      	print           	(3:4)->(3:9)
    ( 13) OP        	(               	(3:9)->(3:10)
    ( 14) NAME      	i               	(3:10)->(3:11)
    ( 15) OP        	)               	(3:11)->(3:12)
    ( 16) NEWLINE   	\n              	(3:12)->(3:13)
    ( 17) DEDENT    	                	(4:0)->(4:0)
    ( 18) ENDMARKER 	                	(4:0)->(4:0)

    Compact summary:
    [NAME:for] [NAME:i] [NAME:in] [NAME:range] [OP:(] [NUMBER:3] [OP:)] [OP::] [NEWLINE:
    ] [COMMENT:# Display outputs to inspect token strings, token IDs, and decoder round-trips.] [NL:
    ] [INDENT:    ] [NAME:print] [OP:(] [NAME:i] [OP:)] [NEWLINE:
    ] [DEDENT:] [ENDMARKER:]
##
## 8.2. Indentação e formatação entre linguagens 

A indentação diferencia linguagens. Em Python, ela é sintaticamente relevante: espaços no início da linha tornam-se tokens especiais **INDENT** e **DEDENT**, que definem blocos. Sem esses tokens corretos, o programa não pode ser analisado [36]. Em C ou Java, a indentação não é sintática: delimitadores como `{}` definem os blocos, e os espaços servem apenas como separadores, sendo descartados pelo tokenizador [35]. O analisador léxico também descarta comentários entre tokens.
#
# 9. Uma breve passagem da tokenização à vetorização

A tokenização é uma ponte importante entre a linguagem humana e a "linguagem dos LLMs": sua escolha afeta a eficiência, a cobertura, a consistência e a preservação de significado. Em geral, o nível de subpalavras é a solução mais robusta, equilibrando ampla representação do vocabulário e eficiência computacional.

Depois de tokenizar o texto, o desafio é traduzir os tokens para uma linguagem que os modelos possam manipular: **números**. Entra então a **vetorização de tokens**, que converte cada token em uma lista numérica de alta dimensão, um vetor. O tema renderia um artigo inteiro, mas o resultado é um espaço geométrico em que as direções representam agrupamentos semânticos de tokens e que o LLM manipula para produzir e moldar textos.

Compreender a função da tokenização na formação desse espaço semântico, longe de ser apenas um detalhe técnico, é fundamental para entender como o significado emerge nos grandes modelos de linguagem.
#
# 10. Referências

[1] WORD, subword, and character-based tokenization: know the difference, Towards Data Science. Available at: https://towardsdatascience.com/word-subword-and-character-based-tokenization-know-the-difference-ea0976b64e17/. Accessed: Sep. 10, 2025.

[2] Summary of the Tokenizers, Hugging Face Documentation. Available at: https://huggingface.co/docs/transformers/tokenizer_summary. Accessed: Sep. 10, 2025.

[3] Rule-Based Tokenization in NLP, GeeksforGeeks, Oct. 2025. Available at: https://www.geeksforgeeks.org/nlp/rule-based-tokenization-in-nlp/?utm_source=chatgpt.com. Accessed: Oct. 10, 2025.

[4] D. Jurafsky and J. H. Martin, Speech and Language Processing (3rd ed. draft), Stanford University. Available at: https://web.stanford.edu/~jurafsky/slp3/. Accessed: Oct. 5, 2025.

[5] J. Yang, "Rethinking Tokenization: Crafting Better Tokenizers for Large Language Models," arXiv preprint arXiv:2403.00417, 2024. Available at: https://arxiv.org/pdf/2403.00417. Accessed: Oct. 1, 2025.

[6] spaCy, Tokenization. In: Linguistic Features. Available at: https://spacy.io/usage/linguistic-features#tokenization. Accessed: Sep. 23, 2025.

[7] How many words are in the English language?, English Live. Available at: https://englishlive.ef.com/en/blog/language-lab/many-words-english-language/. Accessed: Sep. 10, 2025.

[8] X. Zhang and Y. LeCun, "Text Understanding from Scratch," arXiv preprint arXiv:1502.01710v5 [cs.LG], 2015. Available at: https://arxiv.org/abs/1502.01710v5. Accessed: Sep. 22, 2025.

[9] The Unicode Standard, Version 17.0 - Chapter 2: "Code Points and Characters". Unicode Consortium, 2024. [Online]. Available at: https://www.unicode.org/versions/latest/core-spec/chapter-2/. Accessed: Oct. 10, 2025.

[10] Z. Alyafeai et al., "Between words and characters: A brief history of open-vocabulary modeling and tokenization in NLP," arXiv preprint arXiv:2112.10508, 2021. [Online]. Available at: https://arxiv.org/abs/2112.10508. Accessed: Sep. 16, 2025.

[11] C. Si et al., "Sub-character tokenization for Chinese pretrained language models," Transactions of the Association for Computational Linguistics, vol. 11, pp. 572--588, 2023.

[12] N. Freed and B. Thompson, "UTF-8, a transformation format of ISO 10646," Internet Engineering Task Force (IETF) RFC 3629, 2003. Available at: https://datatracker.ietf.org/doc/html/rfc3629. Accessed: Oct. 10, 2025.

[13] A. K. Singh and D. J. Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs," arXiv preprint arXiv:2402.14903v1, 2024. Available at: https://arxiv.org/abs/2402.14903. Accessed: Sep. 10, 2025.

[14] P. Gage, "A new algorithm for data compression," The C Users Journal, vol. 12, no. 2, pp. 23--38, Feb. 1994.

[15] L. Kozma and J. Voderholzer, "Theoretical Analysis of Byte-Pair Encoding," arXiv preprint arXiv:2411.08671v1 [cs.DS], 2024. Available at: https://arxiv.org/abs/2411.08671v1. Accessed: Sep. 22, 2025.

[16] M. Schuster and K. Nakajima, "Japanese and Korean voice search," in Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP), Kyoto, 2012, pp. 5149--5152.

[17] Hugging Face, "WordPiece tokenization," Hugging Face Course - Chapter 6, 2024--. [Online]. Available at: https://huggingface.co/docs/course/en/chapter6/6. Accessed: Oct. 11, 2025.

[18] Penn State Department of Statistics, "1.2 -- Maximum Likelihood Estimation," STAT 415: Introduction to Mathematical Statistics. [Online]. Available at: https://online.stat.psu.edu/stat415/lesson/1/1.2. Accessed: Oct. 10, 2025.

[19] Unigram tokenization, Hugging Face LLM Course. Available at: https://huggingface.co/learn/llm-course/chapter6/7. Accessed: Sep. 17, 2025.

[20] T. Kudo, "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates," in Proc. 56th Annual Meeting of the Association for Computational Linguistics (ACL), Melbourne, 2018, pp. 1792--1803.

[21] J. Ács, "Exploring BERT's vocabulary," 2019. Available at: https://juditacs.github.io/2019/02/19/bert-tokenization-stats.html. Accessed: Sep. 30, 2025.

[22] X. Wang, S. Ruder, and G. Neubig, "Multi-view Subword Regularization," arXiv preprint arXiv:2103.08490, 2021. Available at: https://arxiv.org/abs/2103.08490. Accessed: Sep. 30, 2025.

[23] C. W. Schmidt, V. Reddy, H. Zhang, A. Alameddine, O. Uzan, Y. Pinter, and C. Tanner, "Tokenization Is More Than Compression," arXiv preprint arXiv:2402.18376, 2024. Available at: https://arxiv.org/abs/2402.18376. Accessed: Oct. 10, 2025.

[24] J. Lundin, A. Zhang, N. Karim, H. Louzan, V. Wei, D. Adelâni, and C. Carroll, "The Token Tax: Systematic Bias in Multilingual Tokenization," arXiv preprint arXiv:2509.05486, Sep. 2025.

[25] Jieba, jieba - Python Chinese text segmentation. Available at: https://pypi.org/project/jieba/. Accessed: Sep. 23, 2025.

[26] Atilika, Kuromoji -- Japanese Morphological Analyzer. Available at: https://www.atilika.org/. Accessed: Sep. 23, 2025.

[27] A. Abdelali, K. Darwish, N. Durrani, and H. Mubarak, "Farasa: A Fast and Furious Segmenter for Arabic," in Proc. NAACL 2016 Demonstrations, San Diego, CA, 2016, pp. 11--16. Available in: https://aclanthology.org/N16-3003/. Accessed: Sep. 23, 2025.

[28] Z. Alyafeai, M. Al-Shaibani, M. Ghaleb, and I. Ahmad, "Evaluating Various Tokenizers for Arabic Text Classification," King Fahd University of Petroleum and Minerals, Dhahran, Saudi Arabia, Sep. 2021.

[29] A. Kunchukuttan and P. Bhattacharyya, "Orthographic Syllable as basic unit for SMT between Related Languages," arXiv preprint arXiv:1610.00634, 2016. [Online]. Available: https://arxiv.org/abs/1610.00634. Accessed: Oct. 10, 2025.

[30] T. Kudo and J. Richardson, "SentencePiece: A simple and language-independent subword tokenizer and detokenizer for neural text processing," arXiv preprint arXiv:1808.06226, 2018. Available at: https://arxiv.org/abs/1808.06226. Accessed: Sep. 23, 2025.

[31] D. Ataman, M. Negri, M. Turchi, and M. Federico, "Linguistically Motivated Vocabulary Reduction for Neural Machine Translation from Turkish to English," The Prague Bulletin of Mathematical Linguistics, no. 108, pp. 331--342, 2017.

[32] P. Rust, J. Pfeiffer, I. Vulić, S. Ruder, and I. Gurevych, "How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models," in Proc. ACL/IJCNLP 2021 (Vol. 1: Long Papers), pp. 3118--3135. doi:10.18653/v1/2021.acl-long.243.

[33] G. Lample and F. Charton, "Deep Learning for Symbolic Mathematics," arXiv preprint arXiv:1912.01412, 2019. Available at: https://arxiv.org/abs/1912.01412. Accessed: 8 Oct. 2025.

[34] A. V. Aho, M. S. Lam, R. Sethi, and J. D. Ullman, Compilers: Principles, Techniques, and Tools, 2nd ed., Addison Wesley, 2006.

[35] A. W. Appel, Modern Compiler Implementation in C, Cambridge University Press, 2002.

[36] Python Software Foundation, The Python Language Reference: Lexical Analysis. Available at: https://docs.python.org/3/reference/lexical_analysis.html. Accessed: Sep. 23, 2025.
