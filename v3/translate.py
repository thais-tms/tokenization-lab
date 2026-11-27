"""Paragraph-aligned Portuguese translation; source code and recorded outputs stay verbatim."""
import json,re
from pathlib import Path
source=Path(__file__).parent/'assets/tokenization-original.md'
s=source.read_text()
blocks=re.split(r'\n\s*\n',s)
p=[]
in_code=False
for b in blocks:
 if '```' in b:
  if b.count('```')%2: in_code=not in_code
  continue
 if in_code or b.startswith(('    ','<','|','>','$$','#','\\')) or not b.strip(): continue
 p.append(b)
translations=r'''Faz pouco mais de dois anos que os grandes modelos de linguagem (LLMs) chegaram ao público geral e, para algumas pessoas, a precisão — ou ao menos a aparente precisão — de suas respostas ainda parece mágica. Mas, longe de qualquer magia, os LLMs são modelos capazes de processar e gerar texto depois de passar por etapas exaustivas de treinamento, como camadas de Transformers, retropropagação, ajuste fino e aprendizado por reforço.
|||No entanto, para que todo esse treinamento aconteça, uma etapa crucial, embora frequentemente negligenciada, precisa ocorrer: a **tokenização**. Ela é o primeiro passo da conversão de entradas de texto em números que as máquinas possam manipular. Para isso, modelos tokenizadores são treinados para dividir o texto em unidades menores chamadas tokens, seguindo regras específicas e construindo seus próprios dicionários desses **tokens**, também chamados vocabulários. Depois de treinado, o tokenizador pode mapear um novo texto em tokens e seus IDs (índices), procurando os trechos correspondentes no vocabulário. A Figura 1 apresenta um exemplo de uso de um tokenizador pré-treinado, neste caso, o do GPT. [1,2]
|||Para tornar essa ideia mais intuitiva, podemos pensar na tokenização como o **processo de mastigação no sistema digestivo**: assim como mastigar divide os alimentos em pedaços menores para que possam ser engolidos e digeridos pelo estômago e pelos intestinos, a tokenização divide o texto em unidades manejáveis para que as etapas seguintes do treinamento dos LLMs, como os Transformers, possam aprender com a informação ou, em outras palavras, extrair seus nutrientes.
|||Existem diferentes tipos e métodos de tokenização que serão examinados neste artigo. Para compreender melhor seus pontos fortes e suas limitações, propomos quatro métricas principais de avaliação:
|||- **Cobertura** → Até que ponto o tokenizador consegue representar qualquer entrada possível? Ele lida com palavras raras, números, emojis e textos multilíngues sem lacunas?
|||- **Eficiência** → Quão compacta é a codificação do texto? Ela minimiza o número de tokens por frase, equilibrando o tamanho do vocabulário e o comprimento da sequência?
|||- **Consistência** → Quão uniformes são os padrões de segmentação? Uma mesma palavra é sempre segmentada da mesma maneira? Existem tokens redundantes?
|||- **Preservação de significado** → Os tokens gerados constituem unidades de significado? O tokenizador captura relações semânticas entre palavras semelhantes?
|||Em síntese, obter um modelo de linguagem consistente e eficiente exige um tokenizador bem projetado. Isso demanda treinamento com um conjunto de dados suficientemente grande e diverso para assegurar um vocabulário abrangente, sem deixar fragmentos relevantes do texto sem representação. Ao mesmo tempo, o tokenizador precisa segmentar a entrada em um número razoável de tokens, evitando tanto a fragmentação excessiva quanto a redundância.
|||Esta seção instala e configura as dependências necessárias para executar o notebook. As bibliotecas abaixo são essenciais para tarefas de Processamento de Linguagem Natural (PLN), visualização de dados e tokenização de texto.
|||É compreensível que o conceito de tokenização evoque quase automaticamente a ideia de dividir o texto em **palavras**; afinal, é assim que estamos acostumados a ler, ao menos os falantes de inglês e das línguas românicas.
|||A ideia mais intuitiva e simples é dividir as frases a cada espaço em branco, processo chamado **Whitespace-Based Tokenization (WBT)**. Trata-se de uma técnica baseada em regras: segue uma regra fixa, sem parâmetros aprendíveis para otimizar a segmentação. Assim, o treinamento desses tokenizadores se concentra apenas em construir um vocabulário de palavras conhecidas e atribuir IDs únicos a elas. Em geral, define-se um tamanho máximo de vocabulário *k* e selecionam-se as *k* palavras mais frequentes do corpus de treinamento [3].
|||Embora simples, essa abordagem tem limitações importantes [1], começando pela **cobertura dependente do idioma**. Quando as palavras são separadas por espaços, como em inglês, português ou francês, o método consegue tokenizá-las. Entretanto, os espaços não são o paradigma de todos os sistemas de escrita. Algumas línguas, como japonês, chinês, hebraico, tailandês ou birmanês, não têm marcadores explícitos de fronteira de palavra como os espaços, tornando a WBT incapaz de tokenizar seus textos [4]. A seção 6 discute a tokenização de outros idiomas.
|||Outro problema está relacionado à **consistência**. Como as fronteiras dos tokens são definidas apenas pelos espaços, palavras seguidas de pontuação são tratadas como tokens inteiramente novos, como mostra o Exemplo 1 do notebook Colab. Isso adiciona ao vocabulário múltiplas entradas da mesma palavra, uma para cada variação de pontuação [2].
|||Além disso, o método não **preserva as relações de significado** entre palavras compostas e seus componentes. Por exemplo, não conecta "sunflower" a "sun", nem "grandfather" a "father". Essas relações precisam ser aprendidas em etapas posteriores do treinamento, com maior custo. A WBT também não reutiliza os tokens das palavras componentes: cria tokens inteiramente novos para cada palavra composta.
|||Esses fatores aumentam o vocabulário necessário para representar essencialmente o mesmo conjunto de palavras. Como seu tamanho é predeterminado, a presença dessas duplicatas aumenta a probabilidade de outras palavras ficarem fora dele: são as **palavras fora do vocabulário (Out-Of-Vocabulary, OOV)**. Isso reduz a **eficiência** do tokenizador, pelo dicionário maior, ou limita sua cobertura ao aumentar o número de OOVs [2].
|||Uma alternativa à WBT é a **Punctuation-Based Tokenization (PBT)**. Além dos espaços, esse modelo usa a pontuação das frases para separar palavras em tokens. Cada sinal é armazenado em um token separado, evitando que palavras seguidas de pontuação sejam tratadas como palavras novas, como ocorria na tokenização por espaços [1].
|||Embora resolva o problema das cópias com pontuação, o modelo mantém a maioria das limitações da WBT e apresenta uma nova [2]: existem situações em que a pontuação faz parte das unidades, como em e-mails, telefones, URLs ou números decimais. Não queremos que essas unidades sejam fragmentadas pela PBT, pois isso perde seu valor semântico, como mostra o Exemplo 1.
|||Em síntese, nenhum desses dois métodos brutos apresenta desempenho suficiente para servir como tokenizador final dos grandes modelos de linguagem atuais [5]. Ainda assim, diversos pipelines modernos usam uma segmentação inicial em palavras antes do processamento por subpalavras.
|||Nesses casos, é comum empregar tokenizadores como o **SpaCy** [6], que usa regras cuidadosamente construídas e exceções lexicais em lugar da simples divisão por espaços ou pontuação, oferecendo um pré-processamento mais robusto para a tokenização posterior por subpalavras.
|||Embora seja comum normalizar o texto convertendo as palavras para minúsculas, simplificando o vocabulário ao tratar "Cat" e "cat" como o mesmo token, o SpaCy preserva a capitalização original, apesar do aumento de memória e das entradas duplicadas. Essa escolha melhora a precisão linguística em tarefas posteriores, como reconhecimento de entidades nomeadas (NER), nas quais a capitalização pode carregar informação semântica importante, por exemplo, Apple e apple [6].
|||Assim, o SpaCy mantém informações contextuais que seriam perdidas com a normalização, mas permite normalizar o texto em etapas posteriores que exijam entradas sem distinção entre maiúsculas e minúsculas [6].
|||# 3. Tokenização por caracteres: dividindo até a base

A lógica desse tipo de tokenizador é direta: embora uma língua possa conter milhares de palavras, elas são compostas por um conjunto limitado de caracteres.
|||Por exemplo, embora existam aproximadamente 170 mil palavras distintas em inglês, segundo o Oxford English Dictionary [7], qualquer texto nessa língua pode ser representado com pouco mais de uma centena de caracteres, incluindo não apenas as 26 letras, mas também dígitos, espaços, pontuação e símbolos comuns [8].
|||Para processar idiomas com acentos, outros alfabetos, emojis ou símbolos matemáticos, é necessário mais de uma centena de caracteres. Por isso, a tokenização por caracteres se apoia no Unicode, um sistema padronizado que atribui um ponto de código único a cada caractere dos sistemas de escrita do mundo, assim como a símbolos, pontuação e emojis [9].
|||Essa tokenização mapeia cada ponto de código para um único token. Portanto, o total de tokens da sequência corresponde exatamente ao número de caracteres da entrada, como ilustra o Exemplo 2.
|||A contrapartida é que, embora mantenha um dicionário relativamente pequeno em comparação com outros métodos — que podem ultrapassar 800 mil tokens —, ela gera sequências muito mais longas, como ilustra o Exemplo 3. Isso cria um problema de eficiência, pois exige que o modelo use significativamente mais camadas e parâmetros para capturar dependências entre os caracteres. Como resultado, o treinamento torna-se mais lento e demanda mais memória e computação [10].
|||Uma das principais vantagens desse método é a ***cobertura***. Como o vocabulário é definido no nível dos caracteres, não há palavras desconhecidas (OOVs). Qualquer palavra nova pode ser representada como uma combinação de caracteres já presentes no vocabulário do modelo.
|||Outro aspecto importante é que a ***preservação de significado*** varia entre idiomas. Em línguas baseadas no alfabeto latino, como português ou inglês, dividir o texto em caracteres pode levar à perda de significado, pois um caractere isolado carrega pouca ou nenhuma informação semântica. Em línguas como chinês ou japonês, cada caractere pode carregar significado por si, como mostra o Exemplo 4. Nesses casos, a tokenização por caracteres tende a ser mais natural e eficaz [11].
|||Outra alternativa é converter cada caractere em bytes usando UTF-8: a **tokenização por bytes**. UTF-8 (Unicode Transformation Format — 8 bit) é o padrão dominante de representação digital do texto; codifica cada caractere Unicode em um a quatro bytes, permitindo representar todos os sistemas de escrita e símbolos de forma compacta e compatível com padrões anteriores [12]. Essa abordagem reduz ainda mais o dicionário: basta armazenar os 256 valores possíveis de byte, além de alguns tokens especiais, em vez de manter uma entrada para cada caractere ou símbolo, como ilustra o Exemplo 5.
|||Mesmo assim, a tokenização por bytes conserva os problemas de ***eficiência*** e ***preservação de significado*** da tokenização por caracteres. Se dividir o texto em palavras inteiras não funciona, e dividi-lo em caracteres individuais também apresenta problemas, a resposta pode estar em uma abordagem intermediária: a **tokenização por subpalavras**, que veremos a seguir.
|||A tokenização por subpalavras tornou-se o padrão da maioria dos modelos de linguagem de ponta. Uma **subpalavra** é uma unidade textual maior que um caractere e menor que uma palavra completa, como "grass" e "hopper" em grasshopper.
|||Ela estabelece um equilíbrio: os métodos por palavras correm o risco de produzir vocabulários grandes demais, enquanto os métodos por caracteres são excessivamente granulares e lentos para treinar. Além disso, as subpalavras preservam melhor o ***significado***, pois muitos dos fragmentos produzidos correspondem a morfemas ou partes reconhecíveis das palavras, ajudando o modelo a acompanhar sua estrutura e sentido.
|||Esses métodos são **orientados por dados**: suas regras de segmentação não são predefinidas, mas aprendidas em grandes corpora a partir de padrões estatísticos de coocorrência de caracteres. Para compreender melhor as vantagens e limitações dos três níveis, podemos compará-los lado a lado na Tabela 1:
|||**Tabela 1 — Comparação dos níveis de tokenização**

| Métrica | Palavras | Caracteres | Subpalavras |
|---|---|---|---|
| Cobertura | Dependente do idioma: funciona com fronteiras claras de palavras; falha sem espaços. | Excelente: qualquer palavra pode ser formada por caracteres conhecidos. | Excelente: combina caracteres e subpalavras frequentes. |
| Eficiência | Baixa: vocabulários grandes. | Muito baixa: sequências longas; redes mais profundas e mais treinamento. | Alta: equilíbrio entre vocabulário e comprimento da sequência. |
| Consistência | Baixa: a pontuação pode mudar a segmentação da mesma palavra. | Excelente: tratamento uniforme de cada caractere. | Alta: reduz a redundância entre palavras semelhantes. |
| Preservação de significado | Moderada: perde relações entre palavras compostas e seus componentes. | Dependente do idioma: baixa para escritas alfabéticas, boa para logográficas, como o chinês. | Alta: algumas subpalavras se alinham a morfemas, as menores unidades de significado. |
|||Embora superem as abordagens por palavras e caracteres, os métodos por subpalavras ainda têm limitações: podem introduzir inconsistências e, ocasionalmente, dividir unidades semânticas significativas. As próximas seções examinam os três algoritmos mais usados — **Byte Pair Encoding (BPE), WordPiece e Unigram** —, que diferem na seleção dos tokens e na construção dos vocabulários.
|||Esse é o algoritmo de tokenização mais usado [13], adotado em modelos da família GPT, por exemplo, pelo tokenizador Tiktoken. Sua intuição é simples: o BPE constrói um vocabulário procurando repetidamente os pares de símbolos adjacentes mais frequentes e fundindo-os para armazená-los como novos tokens [2].
|||O processo funciona assim:
|||1. **Inicialização:** comece com um vocabulário contendo todos os caracteres básicos e símbolos especiais encontrados nos dados de treinamento.
|||2. **Contagem de pares:** percorra o corpus e conte todos os pares de símbolos adjacentes.
|||3. **Fusão:** combine o par de unidades adjacentes mais frequente em um novo token e adicione-o ao dicionário.
|||4. **Iteração:** repita os passos 2 e 3 até atingir o tamanho desejado do vocabulário.
|||Essas fusões iterativas produzem um dicionário que se adapta naturalmente aos dados: palavras frequentes como "people" acabam representadas por um único token, enquanto palavras raras são divididas em unidades menores, como mostra o Exemplo 6 [14,15].
|||No momento de uso, chamado inferência, o tokenizador aplica as regras de fusão aprendidas de forma gulosa, da maior fusão válida para a menor, substituindo cada trecho pelo maior token presente no vocabulário. Palavras novas ou raras recorrem a subpalavras menores e, se necessário, aos caracteres básicos. Esse comportamento proporciona ampla ***cobertura*** e sequências relativamente compactas para formas frequentes, melhorando a ***eficiência*** e a ***consistência*** entre palavras semelhantes.
|||As implementações diferem na codificação das fronteiras. Nos vocabulários BPE do tipo GPT, um "Ġ" no início do token indica um espaço anterior, como em "Ġlove", permitindo aprender fronteiras sem um pré-tokenizador separado. Essa convenção aparece no Exemplo 6 e explica a existência de cadeias idênticas com e sem a marca.
|||Uma variante bastante usada, o **BPE por bytes**, como no GPT-2 e seus sucessores, opera sobre bytes UTF-8 em lugar de pontos de código Unicode. Isso garante cobertura independente do idioma, torna o pré-processamento reversível e simples e reduz o alfabeto básico a 256 valores. A contrapartida é uma fragmentação um pouco maior de algumas palavras, além de marcas de espaço e de bytes visíveis no vocabulário, que podem surpreender quem não conhece a convenção.
|||O WordPiece fundamenta os tokenizadores de modelos Transformer conhecidos, como **BERT, DistilBERT e Electra** [2], e surgiu em trabalhos sobre busca por voz em japonês e coreano [16]. Seu funcionamento pode ser resumido nos passos a seguir:
|||1. **Inicialização:** comece com um vocabulário de caracteres básicos e símbolos especiais.
|||2. **Pontuação dos pares:** percorra o corpus e calcule, para cada par adjacente (A, B), um escore de verossimilhança usando a fórmula:
|||3. **Fusão:** una o par de maior escore e adicione o novo token ao dicionário.
4. **Iteração:** repita a pontuação e a fusão até o dicionário atingir um tamanho predefinido [17].
|||O objetivo é priorizar pares que aparecem juntos com muito mais frequência do que seria esperado por acaso. A principal diferença em relação ao BPE é, portanto, usar essa fórmula baseada em probabilidades, em vez da frequência bruta, para decidir quais pares fundir.
|||Em estatística, a verossimilhança quantifica quão prováveis são os dados observados sob um modelo com determinados parâmetros. Ela é uma função dos parâmetros dados os dados, e não uma probabilidade dos próprios parâmetros. Sua maximização é a ideia central da estimação por máxima verossimilhança [18].
|||No WordPiece, o "modelo e seus parâmetros" correspondem a um vocabulário candidato de subpalavras e às segmentações que ele permite. Em cada iteração, pergunta-se se fundir um par adjacente **A B** aumentaria a verossimilhança do corpus sob esse modelo de tokenização. Na prática, usa-se uma aproximação que favorece pares cuja frequência conjunta supera a esperada a partir das frequências individuais.
|||Nessa pontuação, **a ordem importa**: o escore de "AB" geralmente difere do de "BA", assim como "me" tem uma chance diferente de aparecer no texto em comparação com "em".
|||Essa construção orientada por verossimilhança produz um dicionário adaptado aos dados: sequências comuns de vários caracteres, como radicais e afixos, tendem a virar tokens únicos, enquanto palavras raras ou idiossincráticas são divididas em partes menores, como ilustra o Exemplo 7.
|||Na inferência, o WordPiece segmenta cada palavra na sequência mais provável de subpalavras sob o vocabulário aprendido. Implementações da família BERT normalmente marcam subpalavras não iniciais com um prefixo de continuação, como "##ing", e usam um pré-tokenizador de palavras para tratar espaços e pontuação, preservando a consistência entre contextos.
|||O Unigram é um método por subpalavras cujo dicionário, diferentemente de abordagens puramente heurísticas como BPE, é construído sobre bases probabilísticas, supondo cada subpalavra independente das demais. Seu objetivo principal é **identificar um conjunto de subpalavras que minimize a função de perda global** [19]. Ele funciona assim:
|||1. **Inicialização:** comece com um grande vocabulário candidato $V_0$, contendo os caracteres básicos e subpalavras plausíveis.
|||2. **Estimação de probabilidades:** estime $P(t)$ para cada token $t \in V$.
|||3. **Segmentação:** para cada palavra, calcule as segmentações possíveis usando $V$ e escolha a mais provável sob o modelo, geralmente:
|||4. **Cálculo da perda:** calcule a verossimilhança logarítmica negativa (NLL) do corpus. Para cada token, estime o aumento da NLL caso ele seja removido.
|||5. **Poda:** remova a fração inferior de tokens (p%), cuja remoção menos prejudica a verossimilhança, preservando os caracteres básicos.
|||6. **Iteração:** reestime as probabilidades com o dicionário podado. Repita o processo até o dicionário atingir o tamanho desejado.
|||Ao contrário de BPE e WordPiece, que começam com um dicionário mínimo e o expandem, o Unigram adota a estratégia inversa: começa com um dicionário grande e o reduz até um tamanho predefinido. O dicionário inicial pode ser obtido por segmentação preliminar ou pela extração das sequências mais frequentes do corpus para gerar candidatos abrangentes [20]. Essa última abordagem é chamada SentencePiece e será discutida na seção 6.
|||A redução é iterativa e orientada por uma métrica de perda que avalia o dicionário atual no corpus. Para cada token, estima-se o impacto potencial de sua remoção. Tokens cuja exclusão aumenta pouco a perda são menos relevantes e candidatos à eliminação. Para manter a eficiência computacional, não se remove um token por vez: em cada iteração, elimina-se simultaneamente uma fração dos menos relevantes, normalmente entre 10% e 20%.
|||O procedimento se repete até o dicionário atingir o tamanho predefinido. Uma restrição fundamental é preservar os caracteres básicos, como letras individuais, garantindo cobertura e permitindo reconstruir palavras com o dicionário restante. Assim como os outros dois métodos por subpalavras, o Unigram apresenta bom desempenho em consistência, eficiência e preservação de significado.
|||A essência do Unigram está na interação entre avaliação da perda e eliminação de tokens, ligada à maneira como o próprio modelo segmenta o texto. Esse refinamento probabilístico e iterativo permite construir vocabulários de ampla cobertura, eficientes em armazenamento e computação. O Exemplo 8 mostra o algoritmo em ação.
|||As mesmas vantagens que tornam as subpalavras eficazes para preservar significado trazem uma contrapartida importante: os modelos não operam verdadeiramente no nível das letras individuais.
|||A tokenização por subpalavras é como construir uma parede com tijolos prontos: cada tijolo representa um token, otimizado para significado e eficiência. O modelo empilha esses tijolos para formar frases coerentes, mas não consegue olhar dentro de um tijolo para ver cada letra. Em outras palavras, aprende e manipula fragmentos semânticos, enquanto os detalhes finos dos caracteres permanecem ocultos.
|||Um exemplo conhecido na internet ilustra essa limitação: quando se pergunta quantas vezes a letra r aparece em strawberry, modelos de linguagem frequentemente erram a resposta, como mostra a Figura 2.
|||Isso ocorre porque originalmente os modelos não são explicitamente treinados para contagem sistemática e porque as palavras são tokenizadas em partes maiores, em vez de letras individuais, dificultando o uso espontâneo dessa técnica.
|||Versões e atualizações recentes do GPT e de outros modelos tratam essa fraqueza por meio de ajuste fino, etapa posterior do treinamento, com demonstrações passo a passo, como na Figura 3. Em tarefas como soletrar e contar letras, o modelo pode explicitar cada letra, melhorando sua chance de chegar à resposta correta.
|||Embora esteja sendo tratada, essa limitação mostra como a tokenização pode restringir um LLM, tornando difíceis para o modelo tarefas simples para humanos.
|||A tecnologia de modelos de linguagem foi desenvolvida inicialmente com foco principal no inglês, ficando bastante otimizada para essa língua, mas menos adequada a outras, especialmente às que usam alfabetos e sistemas de escrita distintos.
|||Por exemplo, diz-se que o BERT, que usa WordPiece, possui vocabulário multilíngue; entretanto, mais de 70% dele é composto de tokens latinos, com queda acentuada de desempenho em idiomas morfologicamente ricos, como georgiano e bengali, ou de poucos recursos, como birmanês [21].
|||Uma forma de avaliar um tokenizador é analisar o número médio de subpalavras em que cada palavra é dividida, chamado **fertilidade**. Idealmente, a maioria das palavras seria representada por um único token, com fertilidade média próxima de 1.
|||A Figura 4 revela um desafio para determinados idiomas. Enquanto a maioria das palavras em inglês (en) é preservada, idiomas como birmanês (my) apresentam uma cauda longa na distribuição: muitas palavras são fragmentadas em numerosas subpalavras, sugerindo baixa eficiência de tokenização.
|||Embora a compressão, isto é, produzir menos tokens, seja uma métrica útil, a qualidade também depende do alinhamento dos segmentos com estruturas morfológicas e das escolhas de pré-tokenização [23].
|||Avaliações multilíngues recentes mostram que a ineficiência da tokenização prejudica sistematicamente idiomas morfologicamente complexos e de poucos recursos: a acurácia cai com o aumento da fertilidade; por outro lado, um alinhamento melhor entre tokens e unidades linguísticas reduz esse efeito [24]. Isso reforça a necessidade de melhorar estratégias para outros idiomas, especialmente os morfologicamente ricos ou de poucos recursos, reduzindo desvantagens estruturais e promovendo desempenho mais equitativo.
|||A maioria dos métodos tradicionais por subpalavras, como BPE, Unigram e WordPiece, exige pré-segmentação em palavras antes da construção do vocabulário. Em inglês e na maioria das línguas latinas, por exemplo, o spaCy [6] trata fronteiras e casos especiais de pontuação, contrações, e-mails e URLs discutidos na seção 2.
|||Como discutido naquela seção, alguns idiomas não marcam fronteiras por espaços ou apresentam morfologia rica e regras sensíveis ao contexto. São então necessários pré-tokenizadores específicos, como Jieba para chinês [25], Kuromoji para japonês [26] e Farasa para árabe [27].
|||Esses tokenizadores incorporam características linguísticas específicas, como a morfologia flexional e a escrita cursiva do árabe [28]. Para escritas índicas, uma alternativa prática é a tokenização por sílaba ortográfica, que agrupa caracteres escritos como um só bloco, por exemplo, consoante e sinal vocálico [29]. Essas abordagens reduzem a segmentação excessiva e produzem unidades mais estáveis e significativas [28,29].
|||Entretanto, depender de diversos pré-tokenizadores se torna problemático em cenários multilíngues: cada ferramenta introduz convenções e erros próprios, potencialmente gerando inconsistências nos tokens. Integrá-las em um único pipeline também aumenta a complexidade e o custo de manutenção, dificultando a expansão para dezenas de idiomas.
|||Para superar as limitações de pré-tokenizadores específicos, foram desenvolvidas ferramentas como o **SentencePiece**. Apresentado em 2018 por Kudo e Richardson [30], ele trabalha diretamente com texto bruto, sem exigir uma segmentação inicial em palavras.
|||O SentencePiece trata as frases como sequências de caracteres Unicode, cuja versão mais recente suporta mais de 150 mil caracteres: diferentes alfabetos, inclusive de línguas indígenas americanas, além de símbolos musicais, matemáticos e Braille. Isso oferece flexibilidade para trabalhar com textos multilíngues [9].
|||Depois dessa conversão em pontos de código, como no nível de caracteres da seção 3, aplica-se BPE ou Unigram para construir o vocabulário. Em síntese, o SentencePiece pode ser visto como um híbrido entre caracteres e subpalavras, pois lida com cada caractere Unicode e constrói unidades frequentes de subpalavras [30].
|||Essa estrutura torna o SentencePiece **independente do idioma**: o algoritmo não depende de regras ou conhecimento linguístico específicos. Embora o artigo de Kudo e Richardson explique essas vantagens e outras características, o algoritmo não resolve todas as situações [30].
|||O SentencePiece oferece vantagens de engenharia — pipeline único, ausência de regras específicas e cobertura robusta de texto Unicode bruto —, mas não é universalmente ótimo quando a prioridade é a acurácia.
|||Um padrão consistente na literatura é que tokenizadores informados linguisticamente podem superar os puramente estatísticos e independentes de idioma em cenários de poucos recursos e morfologia rica.
|||Para idiomas aglutinativos, como o turco, a Redução de Vocabulário Linguisticamente Motivada (LMVR) melhora a tradução em relação ao BPE, respeitando fronteiras de morfemas e reduzindo cortes prejudiciais. Para escritas índicas, a tokenização por sílaba ortográfica agrupa blocos escritos, semelhantes a aksharas, e supera abordagens por palavras, caracteres ou morfemas quando há poucos dados paralelos, pois suas unidades se alinham melhor à escrita. Vantagens semelhantes foram relatadas em outras famílias morfologicamente ricas e línguas polissintéticas [31].
|||Em cenários monolíngues com muitos recursos, esses ganhos tendem a diminuir. Com dados abundantes, modelos monolíngues com vocabulário ajustado ao idioma normalmente igualam ou superam os multilíngues, e as diferenças entre algoritmos importam menos quando a granularidade média é baixa, cerca de 1 a 1,5 subpalavra por palavra. Ainda assim, o desempenho depende do projeto completo — pré-tokenização, construção do vocabulário e estratégia de inferência —, e não apenas da compressão [32].
|||O SentencePiece continua sendo uma opção forte para escala e portabilidade, especialmente em pipelines multilíngues. Porém, se a acurácia em um idioma específico for prioritária, sobretudo com morfologia rica, escrita sem espaços ou poucos dados, tokenizadores que alinham tokens a morfemas ou unidades ortográficas têm vantagens documentadas. A escolha envolve generalidade operacional e fidelidade linguística: quanto mais a tarefa exige segmentação fiel, mais vale trocar alguma generalidade por um tokenizador adaptado à língua.
#
# 7. Tokenização da matemática
|||Um primeiro ponto importante é entender que os LLMs não sabem matemática. Quando solicitados a calcular, por exemplo, "Quanto é 1+1?", apenas predizem o próximo token mais provável, sem serem dotados de raciocínio matemático. Seus erros não são tão diretos quanto os humanos: mesmo quando as pessoas erram, existe lógica por trás da resposta; para os LLMs, o princípio é a continuação mais comum de "1+1" nos dados de treinamento.
|||Essa limitação suscita questões sobre formas potencialmente mais eficientes de os LLMs interpretarem equações complexas e produzirem respostas mais precisas.
|||Os modelos usam estratégias diferentes para tokenizar números. PaLM, LLaMa e Mistral, por exemplo, usam dígitos individuais, enquanto GPT-3.5 e GPT-4 têm tokens específicos para números de um a três dígitos [13]. Além disso, a direção da tokenização, isto é, qual parte do número é tokenizada primeiro, tem grande impacto no desempenho aritmético.
|||A forma padrão é da **esquerda para a direita (L2R)**, seguindo a escrita em inglês e nas línguas românicas. Existe também a tokenização da **direita para a esquerda (R2L)**, mais próxima da maneira como humanos fazem aritmética no sistema indo-arábico. A Figura 5 e o Exemplo 9 ilustram as diferenças.
|||Um problema da L2R, especialmente ao dividir números em grupos de três dígitos, aparece quando o resultado tem quantidade de dígitos diferente da dos operandos: o **descompasso de comprimento (length mismatch)**, que pode causar erros. A R2L alinha melhor os grupos ao valor posicional — unidades, centenas, milhares —, melhorando a capacidade do modelo de executar operações corretamente.
|||Em "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs" [13], A. K. Singh e DJ Strouse compararam o desempenho de R2L, induzida por vírgulas, e L2R no GPT-3.5, que usa BPE. A acurácia foi de 75,6% com L2R e 97,8% com R2L, um ganho superior a 20% sobre o resultado padrão.
|||Assim, a tokenização exerce papel importante nas capacidades de raciocínio numérico dos LLMs, e os esquemas de tokenização de números merecem atenção para evitar quedas de desempenho e erros de cálculo.
|||Equações complexas aparecem com frequência em computação e em muitas outras áreas, de modo que o modelo precisa tokenizá-las. Alguns tokenizadores incluem símbolos matemáticos no dicionário, mas outros não contêm símbolos raros. Em alguns casos, os bytes que compõem o símbolo fazem parte do dicionário, e o tokenizador usa esses bytes, como mostra o Exemplo 10.
|||Outra possibilidade é usar representações em **LaTeX**. No Exemplo 11, modelos que não conseguiram tokenizar a equação conseguem lidar com sua representação em LaTeX, provavelmente porque encontraram essas sequências no treinamento. Como o LaTeX carrega estrutura semântica e é composto de sequências frequentes e estáveis, torna-se mais fácil tokenizá-lo.
|||Outra abordagem possível é tratar cada símbolo matemático como um token separado, evitando sua divisão em múltiplos tokens ou bytes e reduzindo ruído de segmentação. Porém, o vocabulário precisa incluir explicitamente os símbolos; caso contrário, caracteres raros ou compostos, como "≤", "≠" e "≈", ainda podem ser fragmentados ou normalizados em sequências mais longas. Na prática, muitos tokenizadores usam esquemas híbridos: símbolos para operadores e subpalavras para números e texto [33].
|||A tokenização de linguagens de programação segue uma lógica diferente da linguagem natural. Os tokens são definidos por regras sintáticas e gramaticais estritas da especificação da linguagem. O objetivo é permitir que analisadores e compiladores compreendam a estrutura do código sem ambiguidade.
|||Em programação, a tokenização é geralmente chamada **análise léxica**, a primeira fase de um compilador. O analisador léxico, ou **lexer**, lê a sequência bruta de caracteres do código-fonte, agrupa-os em lexemas e produz uma sequência de tokens. Vejamos algumas definições [34,35].
|||- **token:** categoria abstrata, como *IF*, *IDENTIFIER* ou *NUMBER*. Pode carregar um atributo, como o valor numérico de uma constante.
- **padrão:** regra que define quais sequências pertencem a um token. Por exemplo, *IDENTIFIER* pode corresponder a "letra seguida de zero ou mais letras ou dígitos"; *IF* corresponde aos caracteres literais `if`.
- **lexema:** sequência concreta de caracteres que corresponde a um padrão. Em `x = 42`, os lexemas são *x*, um *IDENTIFIER*, e *42*, um *NUMBER*.
|||Categorias comuns incluem **palavras-chave**, como *if*, *while* e *return*; **identificadores**, como nomes de variáveis e funções; **operadores**, como `+`, `=` e `==`; **literais**, como números, strings e booleanos; **delimitadores**, como `(`, `)`, `{`, `}` e `;`; e **espaços/indentação**, cujo tratamento depende da linguagem.
|||Enquanto a tokenização da linguagem humana equilibra eficiência e significado, a tokenização de programação segue regras da gramática e produz um fluxo sem ambiguidades para o parser. Para ilustrar a distinção, o Exemplo 12 compara os tokens léxicos do tokenizador do Python com as subpalavras do BPE do GPT-2.
|||A indentação diferencia linguagens. Em Python, ela é sintaticamente relevante: espaços no início da linha tornam-se tokens especiais **INDENT** e **DEDENT**, que definem blocos. Sem esses tokens corretos, o programa não pode ser analisado [36]. Em C ou Java, a indentação não é sintática: delimitadores como `{}` definem os blocos, e os espaços servem apenas como separadores, sendo descartados pelo tokenizador [35]. O analisador léxico também descarta comentários entre tokens.
#
# 9. Uma breve passagem da tokenização à vetorização
|||A tokenização é uma ponte importante entre a linguagem humana e a "linguagem dos LLMs": sua escolha afeta a eficiência, a cobertura, a consistência e a preservação de significado. Em geral, o nível de subpalavras é a solução mais robusta, equilibrando ampla representação do vocabulário e eficiência computacional.
|||Depois de tokenizar o texto, o desafio é traduzir os tokens para uma linguagem que os modelos possam manipular: **números**. Entra então a **vetorização de tokens**, que converte cada token em uma lista numérica de alta dimensão, um vetor. O tema renderia um artigo inteiro, mas o resultado é um espaço geométrico em que as direções representam agrupamentos semânticos de tokens e que o LLM manipula para produzir e moldar textos.
|||Compreender a função da tokenização na formação desse espaço semântico, longe de ser apenas um detalhe técnico, é fundamental para entender como o significado emerge nos grandes modelos de linguagem.
#
# 10. Referências'''
tr=translations.split('\n|||')
assert len(tr)==111,len(tr)
# Replace longest first; a few source paragraphs include subsequent section headings.
for old,new in sorted(zip(p[:111],tr),key=lambda pair:len(pair[0]),reverse=True):
 assert old in s,old[:70]
 s=s.replace(old,new)
headings={
'1. Introduction':'1. Introdução','Setup':'Preparação do notebook','Utilities':'Utilitários','Load common tokenizers (first run may download models)':'Carregar tokenizadores (a primeira execução pode baixar modelos)',
'2. Word-Level Tokenization: the most intuitive alternative':'2. Tokenização por palavras: a alternativa mais intuitiva',
'4. Subword-Level Tokenization: The sweet spot of modern NLP':'4. Tokenização por subpalavras: o equilíbrio do PLN moderno',
'5. Why Models Struggle With Letters and Spelling':'5. Por que modelos têm dificuldade com letras e soletração',
'6. Tokenization of Different Languages':'6. Tokenização de diferentes idiomas','6.1. Pre-tokenization and SentencePiece':'6.1. Pré-tokenização e SentencePiece','6.2. Generality X Accuracy':'6.2. Generalidade × acurácia',
'7.1. Direction of Tokenization':'7.1. Direção da tokenização','7.2. Complex Equations and Symbols':'7.2. Equações e símbolos complexos','8. Tokenization of Programming Languages':'8. Tokenização de linguagens de programação','8.1. How Code is Tokenized':'8.1. Como o código é tokenizado','8.2. Indentation and Formatting Across Languages':'8.2. Indentação e formatação entre linguagens',
'Example 1 - Comparison between Whitespace-Based, Punctuation-Based Tokenization and SpaCy Outputs':'Exemplo 1 — Comparação entre WBT, PBT e SpaCy',
'Example 2 - Character-Level: One Token per Unicode Code Point':'Exemplo 2 — Um token por ponto de código Unicode','Example 3 - Sequence Length Growth at Character Level':'Exemplo 3 — Crescimento da sequência no nível de caracteres','Example 4 - Alphabetic vs Logographic Scripts':'Exemplo 4 — Escritas alfabéticas e logográficas','Example 5 - Byte-Level UTF‑8: Accents Become Multiple Bytes':'Exemplo 5 — Bytes UTF-8: acentos usam múltiplos bytes','Example 6 - Subword BPE: Merge Frequent Pairs':'Exemplo 6 — BPE: fundir pares frequentes','Example 7 - WordPiece: Likelihood‑Driven Merges':'Exemplo 7 — WordPiece: fusões por verossimilhança','Example 8 - Unigram (SentencePiece): Prune by Likelihood':'Exemplo 8 — Unigram: poda por verossimilhança','Example 9 - Numbers: L2R vs R2L Tokenization Intuition':'Exemplo 9 — Números: intuição de L2R e R2L','Example 10 - Math Symbols: When the Vocabulary Contains Them':'Exemplo 10 — Símbolos no vocabulário','Example 11 - LaTeX as a Tokenization Bridge':'Exemplo 11 — LaTeX como ponte de tokenização','Example 12 - Programming Languages: Lexical Tokens vs NLP Subwords':'Exemplo 12 — Tokens léxicos e subpalavras de PLN',
'Figure 1: Illustrating the Tokenization Process':'Figura 1: ilustração do processo de tokenização',
'Figure 2: ChatGPT 4o Counting r\\\'s in \\"strawberry"':'Figura 2: ChatGPT 4o contando letras em strawberry',
'Figure 3: ChatGPT 4o chain-of-though to count letters':'Figura 3: demonstração de contagem de letras no ChatGPT 4o','Figure 4: Distribution of the number of subwords per word across different languages':'Figura 4: distribuição do número de subpalavras por palavra em diferentes idiomas','Figure 5: Tokenization from left-to-right (L2R) and right-to-left (R2L):':'Figura 5: tokenização da esquerda para a direita (L2R) e da direita para a esquerda (R2L)'
}
for a,b in headings.items():s=s.replace(a,b)
# The English original is always retained separately, including captions, code and output.
Path(__file__).with_name('assets').joinpath('tokenization-pt.md').write_text(s)
captions=r'''**Legenda.** Exemplo de tokenização de uma frase em inglês, mostrando o texto segmentado e os tokens mais frequentes com seus IDs. O total de tokens da frase não é igual ao número de entradas únicas do dicionário: tokens repetidos compartilham o mesmo ID. A imagem foi gerada com o tokenizador on-line do GPT for Work. Experimente seus próprios textos para compreender o processo.

**Fonte.** [GPT for Work](https://gptforwork.com/tools/tokenizer).
|||**Legenda.** O código compara três estratégias: WBT, PBT e o tokenizador baseado em regras do SpaCy.

- **WBT:** divide apenas pelos espaços, gerando tokens redundantes como "programming." e "programming".
- **PBT:** separa a pontuação em tokens independentes, evitando duplicatas, mas fragmentando e-mails e números decimais.
- **SpaCy:** usa regras linguísticas para pontuação, contrações e casos especiais, preservando unidades como "did" + "n't", "tokenization.guy@mail.com" e "$1.234,56".

Os exemplos mostram o compromisso entre simplicidade e precisão linguística.
|||**Legenda.** Cada caractere, isto é, ponto de código Unicode, torna-se um token, garantindo cobertura, mas produzindo sequências mais longas.
|||**Legenda.** Comparam-se as contagens para amostras curtas, médias e longas. Em frases pequenas, o nível de caracteres pode parecer pouco desvantajoso; conforme o texto aumenta, suas sequências ficam muito maiores que as dos níveis de palavras e subpalavras, discutido a seguir.
|||**Legenda.** Compare uma palavra alfabética inglesa com uma palavra logográfica chinesa para observar a preservação de significado.

- **Inglês: "house"** → [h, o, u, s, e]. As letras isoladas não carregam o conceito de casa; ele emerge de sua combinação.
- **Chinês: "家"** (jiā, casa) → [家]. O caractere já representa casa ou lar, preservando significado nesse nível.
|||**Legenda.** O caractere "é" é dividido nos bytes C3 e A9. O vocabulário fica menor, pois não precisa de entradas separadas para cada caractere acentuado: usa suas combinações de bytes.
|||**Legenda.** Comparação entre palavras, caracteres e subpalavras segundo cobertura, eficiência, consistência e preservação de significado. As subpalavras equilibram o tamanho do vocabulário e o comprimento das sequências das outras abordagens.

**Fonte.** Autores.
|||**Legenda.** Saída do GPT-2 para duas frases:

- "The old man wrote a short note to his friend." — apenas palavras comuns.
- "The fey creature spoke with floccinaucinihilipilification of human worries" — inclui palavras raras.

As palavras comuns da primeira frase são tratadas como tokens únicos. As duas palavras raras da segunda, uma curta e outra longa, são divididas em múltiplos tokens, pois suas sequências são incomuns. "Ġ" indica espaço antes do token.

Veja a implementação passo a passo no [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/5) e no [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section5.ipynb).
|||**Legenda.** Saída do BERT para as mesmas duas frases:

- "The old man wrote a short note to his friend."
- "The fey creature spoke with floccinaucinihilipilification of human worries"

Observa-se a relação entre raridade e quantidade de tokens. O prefixo "##" marca tokens que começam no meio de uma palavra segmentada.

Veja o [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/6) e o [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section6.ipynb).
|||**Legenda.** Saída do tokenizador T5 para as mesmas duas frases, exibindo comportamento semelhante ao dos anteriores. Muitos tokens começam com "▁", uma codificação de espaço: a marca indica um espaço antes do token. Por consistência, ela também é inserida por padrão no primeiro token da entrada.

Veja o [artigo da Hugging Face](https://huggingface.co/learn/llm-course/chapter6/7) e o [notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/master/course/en/chapter6/section7.ipynb).
|||**Fonte.** GPT 4o.
|||**Fonte.** GPT 4o.
|||**Legenda.** Eficiência do tokenizador em seis idiomas: inglês (en), russo (ru), árabe (ar), bengali (bn), georgiano (ka) e birmanês (my). Contraste entre idiomas em que a maioria das palavras permanece inteira, como en e ru, e os de maior fragmentação, especialmente my e ka, com possíveis impactos no desempenho.

**Fonte.** WANG, 2021 [22].
|||**Legenda.** Comparação visual entre tokenização da esquerda para a direita (L2R) e da direita para a esquerda (R2L).

**Fonte.** SINGH, 2024 [13].
|||**Legenda.** O código demonstra L2R e R2L, usando vírgulas para induzir R2L. A divisão dos números em tokens a partir de cada direção mostra como a ordem afeta a representação numérica, como na Figura 5.
|||**Legenda.** Modelos tokenizando equações. Nos exemplos, T5 reconhece todos os símbolos; BERT não tokeniza alguns, ausentes do vocabulário. GPT-2 usa combinações de bytes, como:

- ∫ = âĪ
- π = ÏĢ
- ϕ = Ïķ

As diferenças decorrem do corpus de treinamento de cada modelo, em que alguns símbolos raros podem não aparecer.
|||**Legenda.** Quando símbolos são mal segmentados, o LaTeX frequentemente usa subpalavras ASCII familiares que os tokenizadores conseguem tratar.
|||**Legenda.** Tokenização do GPT-2 aplicada a código Python. Treinado em linguagem natural, ele trata o código como texto, dividindo-o em subpalavras como "Ġi" e "Ġrange", em vez de unidades sintáticas, como palavras-chave, identificadores e operadores.
|||**Legenda.** Função utilitária que usa o módulo tokenize do Python para converter código em tokens, exibindo tipo, texto e posições inicial e final, além de um resumo compacto do fluxo.'''.split('\n|||')
quoted=re.findall(r'(?m)^>.*(?:\n(?:>.*|<https[^\n]*))*',s)
assert len(quoted)==len(captions),(len(quoted),len(captions))
for old,new in zip(quoted,captions):s=s.replace(old,'\n'.join('> '+line for line in new.splitlines()),1)
s=re.sub(r'(?m)^### \*\*\*Figure 2:.*$', '### Figura 2: ChatGPT 4o contando a letra r em strawberry',s)
Path(__file__).with_name('assets').joinpath('tokenization-pt.md').write_text(s)
alts={
'fig1a.png':'Figura 1a: frase em inglês dividida em tokens coloridos; a mesma peça recebe a mesma cor.',
'fig1b.png':'Figura 1b: cinco tokens mais frequentes com seus IDs e frequências. The e about aparecem três vezes; thought e vírgula, duas; wondered, uma.',
'graph1.png':'Gráfico original: contagem de tokens em textos curto, médio e longo para SpaCy, WordPiece BERT e caracteres. O nível de caracteres produz sequências muito maiores.',
'fig2.png':'Figura 2: captura histórica do ChatGPT 4o respondendo incorretamente que strawberry contém duas letras r.',
'fig3.png':'Figura 3: captura histórica do ChatGPT 4o explicitando as letras de blueberries e corrigindo sua contagem de e para três.',
'fig4.png':'Figura 4: distribuição do número de subpalavras por palavra em inglês, russo, árabe, bengali, georgiano e birmanês; a fragmentação é maior nos dois últimos.',
'fig5.png':'Figura 5: comparação do agrupamento de dígitos L2R e R2L para a soma de 8302080 e 3529456, com resultado 11831536.'}
for file,alt in alts.items():
 s=re.sub(r'(<img\s+src="figures/'+re.escape(file)+r'"\s+)alt="[^"]*"',lambda m:m.group(1)+'alt="'+alt+'"',s)
Path(__file__).with_name('assets').joinpath('tokenization-pt.md').write_text(s)
