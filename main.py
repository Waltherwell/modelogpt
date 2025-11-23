import tkinter as tk
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from serpapi import GoogleSearch

# ========= CONFIGURAÇÃO ============
SERPAPI_KEY = "1d3436dd7fe3bc7fdc35556efeae6ca889558bbee8bdbc91f40996e08c9e48a7" 

# ========= CARREGAR GPT-2 ============
model_name = "gpt2"
model = GPT2LMHeadModel.from_pretrained(model_name)
tokenizer = GPT2Tokenizer.from_pretrained(model_name)


# ========= BUSCA NA INTERNET ============
def buscar_serpapi(query):
    params = {
        "engine": "google",
        "q": query,
        "api_key": SERPAPI_KEY
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()

        textos = []

        if "organic_results" in results:
            for item in results["organic_results"][:5]:  # só pega 5
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                textos.append(f"- {title}: {snippet}")

        if len(textos) == 0:
            return "Nenhuma informação relevante encontrada."

        return "\n".join(textos)

    except Exception as e:
        return f"Erro na busca: {str(e)}"


# ========= GERAR RESPOSTA GPT-2 ============
def gerar_resposta(texto):
    entrada = tokenizer(
        texto,
        return_tensors="pt",
        truncation=True
    )

    attention_mask = entrada["input_ids"].ne(tokenizer.eos_token_id)

    saida = model.generate(
        input_ids=entrada["input_ids"],
        attention_mask=attention_mask,
        max_new_tokens=200,
        do_sample=True,
        top_k=40,
        top_p=0.9,
        no_repeat_ngram_size=2
    )

    return tokenizer.decode(saida[0], skip_special_tokens=True)


# ========= AÇÃO DO BOTÃO ============
def fazer_pergunta():
    pergunta = entry_pergunta.get()
    text_resposta.delete(1.0, tk.END)

    text_resposta.insert(tk.END, "🔎 Buscando na internet...\n\n")

    pesquisa = buscar_serpapi(pergunta)

    contexto = (
        f"Pergunta: {pergunta}\n"
        f"Resultados da internet:\n{pesquisa}\n"
        f"Resposta:"
    )

    resposta_final = gerar_resposta(contexto)

    text_resposta.delete(1.0, tk.END)
    text_resposta.insert(tk.END, resposta_final)


# ========= INTERFACE TKINTER ============
window = tk.Tk()
window.title("IA com Busca na Web (SerpAPI)")
window.geometry("650x550")

tk.Label(window, text="Digite sua pergunta:", font=("Arial", 13)).pack(pady=10)

entry_pergunta = tk.Entry(window, width=60, font=("Arial", 13))
entry_pergunta.pack(pady=5)

button_perguntar = tk.Button(window, text="Pesquisar e Responder", font=("Arial", 12), command=fazer_pergunta)
button_perguntar.pack(pady=10)

text_resposta = tk.Text(window, height=20, width=70, font=("Arial", 11))
text_resposta.pack(pady=10)

window.mainloop()
