---
name: notebooklm-literatura
description: Consulta a literatura primária do estudo num notebook do NotebookLM, com citação obrigatória e checagem do trecho citado. Use antes de fixar uma decisão de desenho (hiperparâmetro, protocolo, baseline) que dependa do que um artigo diz, para fichar um artigo, para conferir se uma frase nossa é fiel à fonte e para testar se uma lacuna de pesquisa está mesmo aberta. Não use para literatura geral de ML nem para gerar relatórios.
---

# NotebookLM como base de literatura primária

O agente não responde sobre a literatura de memória. Ele pergunta ao notebook,
que só contém os PDFs primários do estudo. Depois confere a resposta nos trechos
citados e só então usa a informação numa decisão. O NotebookLM é o instrumento de
busca, e nunca a fonte citada: quem se cita é o artigo.

## Quando se aplica

- Uma decisão da SPEC depende de um valor ou procedimento de um artigo.
  Exemplos: λ, k e tamanho do mini-batch do GCPAL; corrupção do DGI; split
  temporal usado pelos autores.
- É preciso conferir se o código implementa o que o artigo descreve (revisão de
  fidelidade).
- É preciso fichar um artigo novo: pergunta, dados, split, orçamento de rótulos,
  estatística e limitações.
- Uma frase nossa cita um trabalho e precisa ser checada contra ele (texto do
  artigo, relatório aos orientadores).
- Uma hipótese de lacuna precisa ser derrubada ou confirmada ("nenhuma fonte
  mede X").

**Não se aplica:**
- a literatura geral de ML que não está no notebook;
- buscas de trabalhos novos (use a web e depois acrescente o PDF ao notebook);
- qualquer pedido para gerar relatório, resumo em áudio ou "research" no
  NotebookLM.

## O que conferir antes

1. **Versão da CLI.** `notebooklm --version` deve ser **0.8.4** ou mais nova. A
   0.8.3 aceitava a página pública como se fosse sessão válida e falhava com erro
   de cookie (`__Secure-1PSIDTS`/`SID`). Se aparecer erro de autenticação,
   confira a versão antes de pedir novo login.
2. **Autenticação.** Rode `notebooklm list`. Se falhar, **pare e peça ao
   pesquisador** que rode `! notebooklm login`. O login abre um navegador; o
   agente não faz login.
3. **Notebook certo.** Os IDs ficam fora do git. Leia o
   `NOTEBOOKLM_NOTEBOOK` do ambiente ou pergunte ao pesquisador. Use só notebooks
   com **PDFs primários**. Um notebook com relatórios gerados pelo NotebookLM ou
   páginas web entre as fontes contamina as respostas.
4. **IDs das fontes.** Rode `notebooklm source list -n <id> --json`. Prefira
   perguntar a **uma fonte por vez** (`-s <source_id>`) quando o fato é de um
   artigo específico.
5. **Saída fora do git.** Perguntas e respostas vão para `notes-local/nlm/`, que é
   ignorado pelo git. Notas de literatura nunca são versionadas (AGENTS.md).

## Passos

1. **Escreva a pergunta num arquivo**, a partir de um modelo de `templates/`:

   | Modelo | Uso |
   |---|---|
   | `fichamento.txt` | Ficha de um artigo |
   | `fidelidade.txt` | Código vs. artigo, item por item |
   | `checagem-de-afirmacoes.txt` | Nossas frases vs. a fonte |
   | `lacuna.txt` | "Alguma fonte mede X?" |

   Numere os itens. Peça seção, tabela ou página para cada um.
2. **Rode o script**, que acrescenta a instrução de fidelidade à fonte, impede
   consultas em paralelo, grava JSON e Markdown e lista os trechos citados:

   ```bash
   python .claude/skills/notebooklm-literatura/scripts/nlm_ask.py \
     -n "$NOTEBOOKLM_NOTEBOOK" -s <source_id> \
     --prompt-file notes-local/nlm/q01-gcpal-lambda.txt \
     --out notes-local/nlm/a01-gcpal-lambda
   ```

3. **Confira os trechos**, não só a resposta. Em `a01-….md`, cada `[n]` da resposta
   tem o `cited_text` correspondente. Para cada número que vai entrar numa
   decisão, ache o valor no trecho citado. Se não estiver lá, abra o PDF.
4. **Classifique cada item:**
   - **confirmado no trecho**;
   - **confirmado só no PDF**;
   - **não relatado pela fonte**;
   - **contradito**.
5. **Registre a decisão onde ela vale.** Se mudar o desenho, crie uma nova entrada
   em SPEC §7, citando o artigo com seção, tabela ou figura, e nunca o NotebookLM.
   Se for só nota, ela fica em `notes-local/` ou no ai-memory.

## Formato do resultado

Entregue ao pesquisador uma tabela por pergunta:

| Item | O que a fonte diz | Onde (seção, tabela, página) | Status | Consequência para o estudo |
|---|---|---|---|---|

Acrescente, se houver:
- uma linha com os itens **não relatados**, que viram "a fonte é omissa" na
  metodologia, como no D05;
- os caminhos dos arquivos `a*.md` e `a*.json`.

## Quando parar e perguntar

- **Login expirado** ou CLI com erro de cookie depois de confirmada a versão 0.8.4.
- **Respostas conflitantes:** duas consultas, ou fonte e resposta, se contradizem.
  O NotebookLM já se contradisse sobre o split do GCPAL. Não escolha um lado: mostre
  os dois trechos.
- **O valor só existe na resposta, e não no trecho citado nem no PDF.**
- **A conclusão mudaria a SPEC, a matriz ou o config.** Isso exige uma decisão do
  pesquisador em SPEC §7.
- **A consulta exigiria acrescentar ao notebook** uma fonte que não é PDF primário,
  ou gerar um relatório.

## Regras fixas

- **Nunca `notebooklm ask --new`.** Ele apaga a conversa do servidor sem volta. Para
  isolar contexto, use uma fonte por vez (`-s`) ou `-c <conversation_id>`.
- **Nunca rode duas consultas em paralelo.** O script trava com um arquivo de lock.
- **Nunca gere relatórios** nem importe resultados de "research" como fonte.
- **Nunca coloque IDs de notebook ou respostas em arquivos versionados.**
- **O teste do estudo nunca entra numa pergunta.** O NotebookLM não vê nem recebe
  rótulos ou resultados de teste antes do `elab evaluate`.
