import os
import pandas as pd
import ollama
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from werkzeug.exceptions import HTTPException

# --- Configuração do Flask ---
app = Flask(__name__)
# Onde os arquivos serão salvos
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# Limitar o tamanho do arquivo (ex: 16 Megabytes)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 
ALLOWED_EXTENSIONS = {'csv'} # Permitir apenas arquivos CSV

# Certifique-se de que a pasta de upload existe
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Função auxiliar para verificar a extensão do arquivo
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ----------------------------------------------------
# Lógica de Upload e Análise de Transações
# ----------------------------------------------------

def process_file_and_analyze(filepath):
    """
    Lógica principal de análise: 
    1. Lê o CSV.
    2. Realiza uma análise básica (soma das transações).
    3. Usa Ollama para uma análise avançada/descrição.
    """
    try:
        # 1. Leitura do CSV
        df = pd.read_csv(filepath)

        # 2. Análise básica de transações (Exemplo: soma da coluna 'Valor')
        if 'Valor' not in df.columns:
            raise ValueError("O arquivo CSV deve conter uma coluna chamada 'Valor'.")
        
        total_transactions = len(df)
        total_value = df['Valor'].sum()
        
        summary = (
            f"Análise de Transações:\n"
            f"Número total de transações: {total_transactions}\n"
            f"Valor total das transações: R$ {total_value:.2f}\n"
            f"Amostra dos dados:\n{df.head().to_markdown()}"
        )

        # 3. Integração com Ollama (IA)
        # Use o cliente Ollama para gerar uma análise em linguagem natural
        ollama_prompt = (
            "Aqui está um resumo de transações e uma amostra dos dados:\n"
            f"{summary}\n\n"
            "Com base nestes dados, forneça uma análise concisa "
            "e sugira um padrão interessante que você observou. "
            "Responda em português."
        )

        # Chama a API do Ollama (certifique-se de que o Ollama está rodando)
        response = ollama.chat(
            model='llama3', # Substitua pelo modelo que você puxou
            messages=[{'role': 'user', 'content': ollama_prompt}]
        )
        
        ollama_analysis = response['message']['content']

        return {
            "status": "sucesso",
            "total_transacoes": total_transactions,
            "valor_total": f"R$ {total_value:.2f}",
            "resumo_ia": ollama_analysis
        }

    except FileNotFoundError:
        raise Exception("Erro ao processar o arquivo: Arquivo não encontrado.")
    except pd.errors.EmptyDataError:
        raise Exception("Erro ao processar o arquivo: O arquivo CSV está vazio.")
    except Exception as e:
        # Encapsula quaisquer outros erros de processamento
        raise Exception(f"Erro inesperado durante a análise de dados: {e}")

# ----------------------------------------------------
# Rotas e Endpoints
# ----------------------------------------------------

@app.route('/uploads', methods=['POST'])
def upload_file():
    # 1. Checa se a requisição tem a parte do arquivo
    if 'file' not in request.files:
        return jsonify({"erro": "Nenhuma parte 'file' na requisição."}), 400
    
    file = request.files['file']
    
    # 2. Checa se o usuário selecionou um arquivo
    if file.filename == '':
        return jsonify({"erro": "Nenhum arquivo selecionado."}), 400
    
    # 3. Valida a extensão e salva
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Salva o arquivo temporariamente
        file.save(filepath)
        
        try:
            # 4. Chama a lógica de processamento e análise
            analise_result = process_file_and_analyze(filepath)
            
            # 5. Retorna o resultado da análise
            return jsonify(analise_result), 200
            
        except Exception as e:
            # Em caso de erro na análise, retorna 500
            print(f"Erro de análise: {e}")
            return jsonify({"erro": str(e)}), 500
        
        finally:
            # Limpeza: remova o arquivo após o processamento
            if os.path.exists(filepath):
                os.remove(filepath)
    else:
        return jsonify({"erro": f"Extensão de arquivo não permitida. Permitido: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

# ----------------------------------------------------
# Implementar Tratamento de Erros Consistente
# ----------------------------------------------------

# Manipulador de erro para Bad Request (400)
@app.errorhandler(400)
def bad_request(error):
    # Trata erros como JSON
    return jsonify({
        'status': 'erro',
        'mensagem': f'Requisição Inválida: {error.description}'
    }), 400

# Manipulador de erro para File Too Large (413 - configurado com MAX_CONTENT_LENGTH)
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        'status': 'erro',
        'mensagem': 'Arquivo muito grande. O limite é de 16MB.'
    }), 413

# Manipulador de erro genérico (500)
@app.errorhandler(Exception)
def handle_exception(e):
    # Passa erros HTTP (como 404) para os manipuladores HTTP nativos
    if isinstance(e, HTTPException):
        return e

    # Loga o erro interno para debugging
    app.logger.error(f'Erro interno do servidor: {e}', exc_info=True)

    # Retorna uma mensagem de erro genérica para o cliente
    return jsonify({
        'status': 'erro',
        'mensagem': 'Ocorreu um erro interno inesperado no servidor.'
    }), 500

# ----------------------------------------------------

if __name__ == '__main__':
    # Execute o Ollama no terminal antes de rodar o Flask: `ollama serve`
    # O Flask estará rodando em http://127.0.0.1:5000/
    app.run(debug=True)