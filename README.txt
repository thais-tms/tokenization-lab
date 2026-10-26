TOKENIZATION LAB

Abra dist/index.html em qualquer navegador. O arquivo contém HTML, CSS,
JavaScript, o texto do estudo e a gravura da abertura incorporada ao próprio
HTML, sem dependências externas para as interações ou para a imagem.
Não é necessário instalar bibliotecas, usar servidor ou fornecer chaves de API.

Idiomas
Use o seletor PT-BR / EN-US no cabeçalho para alternar entre português
do Brasil e inglês americano. A preferência é salva no navegador quando
o armazenamento local está disponível. Os textos digitados e o estado
das demonstrações são preservados durante a troca. O estudo original
incorporado ao final permanece em inglês.

Apresentação
Texto de leitura em IBM Plex Serif, com a fonte incorporada ao HTML.
Títulos e subtítulos em serifa contrastante; detalhes de interface em fonte
monoespaçada. Fundo off-white, preto e vermelho.

A textura de jornal aparece nas faixas de abertura, com uma camada clara
e esmaecimento que mantêm o texto legível; o guia tem fundo liso. A gravura centralizada
é o título visual da abertura (h1); a pergunta é o subtítulo (h2), seguida
pela frase introdutória em um terceiro nível (h3).

O sumário agrupa Fundamentos, Métodos de tokenização e Perguntas e aplicações,
com barra de rolagem e capítulo ativo visível. No celular, o sumário pode
ser aberto e recolhido; Escape fecha a lista e devolve o foco ao botão.
Os nomes das seções permanecem em uma linha.

A página inicial contém a abertura e um percurso horizontal com Fundamentos,
técnicas e perguntas. As prévias aparecem abaixo da linha de tópicos por mouse ou
foco de teclado. No celular, “Ver resumo” seleciona cada cartão; a linha tem rolagem horizontal.
O percurso usa títulos monoespaçados, chaves e setas vermelhas.
A caixa de prévia tem altura fixa: 320 px no computador, 260 px em telas
baixas e 320 px no celular.
A troca usa esmaecimento de 220 ms, desativado se houver preferência por
movimento reduzido. Textos que excedam a caixa podem ser rolados.

A página Fundamentos reúne três exemplos graduais: Ana lê livros e Ana escreve histórias!, uma frase
com nome repetido, dinheiro e pontuação, e uma palavra dividida em unidades
de tamanhos diferentes. A explicação de IDs e embeddings vem em seguida.

Texto principal: 20 px no computador e 18 px no celular.
Exceção solicitada para o guia no computador: nomes em 15 px e números
em 14 px. A pergunta da abertura usa até 44 px e 32 px no celular.

A fonte e as imagens estão incorporadas ao HTML para uso offline.
As cópias dos arquivos originais também estão em dist/assets/.
IBM Plex Serif: https://github.com/IBM/plex
Licença da fonte em dist/assets/fonts/LICENSE.txt.

Revisão de clareza
As comparações explicam os termos usados e relacionam a ideia a um exemplo.
“gato dorme” demonstra dois tokens por palavras e dez por pontos de código,
incluindo o espaço. As vantagens, limitações e a síntese final explicam as
condições e consequências de cada abordagem em português e inglês.

Conteúdo
- Página inicial com percurso horizontal e prévias contextuais.
- Página Fundamentos com exemplos de tokenização, vocabulário, IDs e vetores.
- Percurso visual com fundamentos, técnicas e perguntas.
- Pontos navegáveis com prévias por mouse, foco e expansão no celular.
- Onze seções em português e inglês, com explicações e exemplos.
- Separação por espaços, pontuação ASCII, pontos de código e bytes UTF-8.
- Seções próprias para BPE, WordPiece e Unigram.
- Treinamento BPE didático, com fusões passo a passo e corpus editável.
- Aplicação das fusões aprendidas a texto novo, sem novo treinamento.
- Exemplos selecionáveis de Unicode composto e decomposto.
- WordPiece com vocabulário editável, diagnóstico de trechos ausentes e [UNK].
- Explicação do treinamento WordPiece em seção expansível.
- Unigram com duas probabilidades visíveis no controle e comparação de caminhos.
- Comparação visual de letras e subpalavras, sem exercício de contagem humana.
- Agrupamento numérico com posições decimais e comparação de prefixos.
- Analisador lexical didático de código, com categorias explicadas.
- Vocabulário fixo consultável; IDs estáveis e peças ausentes como [UNK].
- Exemplos antecipados e conclusões adaptadas ao assunto de cada seção.
- Comparações simultâneas: quatro regras locais, Unicode, BPE e WordPiece.
- Unigram com candidatos em posições fixas e indicação de maior probabilidade.
- Frases equivalentes em português e japonês sob as mesmas regras locais.
- Matriz de dois números por duas direções de agrupamento.
- Quadros pareados para letras, conceitos de código e conclusões.
- Tabela completa dos embeddings ilustrativos.
- Rolagem horizontal própria nos quadros largos em telas pequenas.
- Embeddings ilustrativos e quiz.
- Texto integral do estudo em inglês na última seção; figuras no original.

As demonstrações são implementadas em JavaScript neste HTML, locais e didáticas.
Não consultam APIs, serviços online ou bibliotecas externas de tokenização.
A comparação de idiomas usa regras locais, sem medir a fragmentação de um
tokenizador aprendido. Não carregam tokenizadores
pré-treinados de GPT, BERT, spaCy ou SentencePiece.

Para GitHub Pages
Copie dist/index.html para index.html na raiz do repositório ou para docs/index.html.
Nas configurações de Pages, selecione a branch e a pasta correspondentes.
O arquivo pode ser hospedado em qualquer serviço de páginas estáticas.

Autoria do estudo: Thaís Martins, Thainara Assis e Gustavo Bernardo.
Revisão: João Gabriel Matos e Thaís Martins.
Fonte: https://github.com/TDRH-Undergraduate-Students/tokenization

A hospedagem Sites criada nesta conversa é privada. A publicação pública e a
alteração do repositório original não foram realizadas.

Abertura em dois painéis de tela inteira
O botão Explore o guia apresenta todo o percurso em um painel que entra
pela direita. O fundo de papel preenche a área abaixo do cabeçalho.
Há retorno à abertura, foco por teclado e preferência por movimento reduzido.
A caixa mantém altura fixa por faixa de tela, com rolagem interna se necessária.
No rodapé, os créditos informam o auxílio de IA, a finalidade de visualização
interativa e os nomes de autoria e revisão, com link para o material original.
Na abertura, os créditos são expansíveis; nas explicações, aparecem abertos.

Revisão de exemplos em inglês
Os exemplos didáticos usam house/houses, cat sleeps e Hello/world; contagens
e vocabulário foram ajustados. As amostras explícitas de português, japonês
e Unicode permanecem quando são parte da comparação.
A entrada lateral não desloca a rolagem ao mover o foco e também responde
à rolagem na abertura. A linha de tópicos usa mais espaço entre os pontos.
O rodapé passou a 15,3 px no computador e 14,4 px no celular (10% menor),
com peso normal em todos os créditos.

O primeiro exemplo usa seis palavras distintas, sete ocorrências de palavras
e uma exclamação: oito tokens e sete entradas de vocabulário. Ana se repete
e recebe o mesmo ID nas duas posições. A tabela mostra as sete entradas.
As versões em português e inglês usam a mesma estrutura e os mesmos IDs.
Os links do cabeçalho Técnicas/Methods e Perguntas/Questions abrem
respectivamente Palavras/Words e Letras e ortografia/Letters and spelling.

Legibilidade: textos em fonte de máquina de escrever usam peso 700,
incluindo nomes e números do guia, rótulos, tokens e campos de exemplos.
O rodapé mantém o peso normal e o tamanho reduzido solicitado.

Os títulos das seções mantêm o preto e a ênfase anterior.
O cabeçalho mantém o visual original claro em todas as páginas:
fundo off-white, texto escuro e destaques em vermelho.

Aproximação ao texto original
A página Fundamentos começa com a metáfora da mastigação, reproduzida
em inglês a partir do Markdown e traduzida para português. Os títulos,
perguntas, explicações, instruções, conclusões, vantagens, limitações e
transições foram aproximados da redação e da organização do estudo.
BPE, WordPiece, letras/ortografia e matemática receberam revisão específica.
O treinamento do WordPiece voltou à explicação principal. Os quatro
critérios retomam cobertura, eficiência, consistência e conservação
de significado. As marcações de referência e os links por seção foram retirados;
o artigo de matemática aparece com título completo e link direto. As descrições da inferência permanecem compatíveis com
os algoritmos locais; as simulações e o estudo incorporado não mudaram.
Verificadas as 11 seções nos dois idiomas e no celular.

Ilustrações e faixas editoriais
A máquina fornecida acompanha o resumo do guia: texto nos dois terços à
esquerda e ilustração no terço à direita, em uma faixa de mesma altura.
No celular, a imagem aparece abaixo da caixa. A boca acompanha a metáfora
da mastigação em Fundamentos. As duas imagens estão incorporadas ao HTML.
A textura de jornal aparece somente nas aberturas: nos capítulos, atrás
do título e da introdução, com esmaecimento para o papel liso. A lateral,
o guia interativo e as demonstrações têm fundo sem textura.

Hierarquia das áreas interativas
Papel quente #F4F0E7 na página, marfim #FFFCF6 nos campos e painéis principais,
areia #E9E0D1 nos resultados e tokens. Bordas aninhadas foram reduzidas;
divisórias e espaço separam as explicações. Vermelho escuro marca links,
seleções e estados ativos. Conteúdo, ordem dos capítulos e algoritmos locais
foram preservados nesta revisão visual, nos dois idiomas.

Ajuste de leitura: texto-base das explicações reduzido em 15%, de 20 para
17 px no computador e de 18 para 15,3 px no celular. Títulos e controles
mantêm o tamanho anterior.

Transições entre capítulos
Os links do guia e os capítulos do sumário usam esmaecimento: 180 ms para
sair e 180 ms para entrar. Cabeçalho e sumário ficam estáveis. Links do
rodapé e botões de voltar mantêm a navegação imediata; a entrada lateral
do guia permanece. Movimento reduzido desativa o esmaecimento.

Exemplos editoriais de Fundamentos
Somente os exemplos 02 e 03 usam a nova composição: número vermelho à
direita, tiras PNG fornecidas com texto HTML sobreposto, colunas sem cartões
e tokens em estilo tipográfico. As três tiras estão incorporadas ao HTML.
Contagens, comparações e conteúdo permanecem iguais nos dois idiomas.

As tiras dos exemplos 02 e 03 têm espaçamento vertical reduzido. A palavra
da tira do exemplo 03 usa fonte monoespaçada em maiúsculas, mantendo o
texto-base e as contagens originais das comparações.

Largura de Fundamentos: as seções abaixo da mastigação usam toda a área
disponível, sem o limite anterior de 850 px. Os passos de IDs e vetores
continuam em duas colunas no computador. Os tipos do primeiro exemplo de
Ana ficaram 20% menores: 27,2 px no computador e 20,8 px no celular.

Extensão editorial às demais páginas
As dez lições após Fundamentos usam numeração serifada vermelha à direita,
divisórias finas, colunas para comparações e tokens com acabamento tipográfico.
Os quatro novos papéis fornecidos foram incorporados ao HTML: faixa larga,
folha horizontal, folha vertical e folha neutra. As imagens são decorativas,
com texto real sobreposto; não recebem foco nem interceptam cliques.
Campos de entrada continuam em marfim e resultados mantêm contraste próprio.
A apresentação de Fundamentos, a abertura, o guia e os créditos foram preservados.

Validação desta extensão
Comparação automática do texto renderizado das 12 rotas em PT-BR e EN-US
contra a versão anterior: conteúdo idêntico, exceto numeração decorativa.
Dados das lições, estrutura estática, valores iniciais e estudo original
permanecem iguais. Os testes das demonstrações e das transições passaram.
Revisão em navegador das dez lições, nos dois idiomas, em computador e
celular: imagens carregadas e nenhuma rolagem horizontal na página inteira.
As comparações extensas continuam com rolagem própria e acesso por teclado.

Laboratório em duas folhas
As abas de método ficam fora das folhas de papel. A entrada e os resultados
ficam lado a lado em telas largas; abaixo de 1100 px, são empilhados para
preservar a leitura. Os quatro indicadores permanecem em uma grade 2 a 2.
Essa composição é compartilhada pelas páginas Palavras, Caracteres e bytes
e Idiomas, com os mesmos controles, exemplos, valores e comportamentos.

Últimos ajustes de exemplos e ilustrações
Números em Georgia negrito vermelho, sem hachura, textura ou efeitos.
Fundamentos começa em 01; a primeira demonstração apresenta exemplo e
explicação em duas colunas e tokens com fonte reduzida em mais 20%.
As folhas dos tokens têm maior folga superior e inferior. As duas faixas
de abertura de IDs e vetores ficam lado a lado no computador.

Oito imagens fornecidas foram incorporadas ao HTML e copiadas para assets.
BPE usa a prensa; Unigram, a gaveta; WordPiece e Letras e ortografia, a lupa;
IDs e vetores, a tabela ilustrativa. Cada idioma usa sua versão pertinente.
As imagens acompanham a primeira explicação e empilham no celular, com
texto alternativo e proporções preservadas. Não substituem demonstrações.
Verificados os cinco capítulos nos dois idiomas: imagens carregadas e
sem transbordamento horizontal. Conteúdo e testes funcionais preservados.

Comparação matemática: grupos mantidos em uma única linha, peças e legendas
mais compactas, colunas alinhadas e rolagem local para números longos.
Regras, destaques de valor posicional e controles preservados.

A estampa do guia de tópicos usa intensidade de 30%. A landing mantém
a intensidade anterior, sem alteração dos cabeçalhos de capítulos.

As folhas de exemplo e pergunta nas aberturas ficam lado a lado em todos
os tamanhos de tela, com texto real quebrando dentro da coluna. O restante
da lição mantém largura total e a ordem dos controles foi preservada.

Margem direita do conteúdo ampliada em 32 px no computador; guia com
60 px de respiro à direita. No celular, margem direita de 28 px.
A textura de abertura dos capítulos continua cobrindo toda a faixa.

Sumário em inglês: Word-level, Character and byte-level, Subword-level: BPE,
Subword-level: WordPiece e Subword-level: Unigram. Rótulos longos quebram
em linhas sem corte; rotas, capítulos e textos explicativos preservados.

Margem direita ampliada em mais 32 px no computador: acréscimo total
de 64 px nos capítulos e 92 px de margem direita no guia.

A nomenclatura por nível aparece no sumário, no guia e no título dos
resumos do guia, em inglês e português, com quebra de linha nos rótulos.
