import os
import json
from pathlib import Path
from datetime import datetime
import fitz
from extraction_agent import create_extraction_agent

def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = ""
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()
        
        doc.close()
        return text.strip()
    
    except Exception as e:
        print(f"❌ Erro ao extrair texto do PDF {pdf_path}: {e}")
        return ""


def process_dataset_folder(
    dataset_path: str,
    groq_api_key: str,
    output_file: str = "resultados_dataset.json",
    model: str = "llama-3.3-70b-versatile"
):
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        print(f"❌ Erro: A pasta {dataset_path} não existe.")
        return
    
    pdf_files = sorted(dataset_dir.glob("*.pdf"))
    
    if not pdf_files:
        print(f"⚠️  Nenhum arquivo PDF encontrado em {dataset_path}")
        return
    
    print("=" * 80)
    print("PROCESSAMENTO DE PETIÇÕES - DATASET")
    print("=" * 80)
    print(f"\nPasta: {dataset_path}")
    print(f"Total de PDFs encontrados: {len(pdf_files)}")
    print(f"Modelo: {model}")
    print()
    
    agent = create_extraction_agent(groq_api_key, model)
    
    all_results = []
    
    for idx, pdf_file in enumerate(pdf_files, 1):
        print(f"[{idx}/{len(pdf_files)}] Processando: {pdf_file.name}")
        
        try:
            print(f"  → Extraindo texto do PDF...")
            petition_text = extract_text_from_pdf(str(pdf_file))
            
            if not petition_text:
                print(f"  ❌ PDF vazio ou erro na extração")
                all_results.append({
                    "filename": pdf_file.name,
                    "error": "Não foi possível extrair texto do PDF",
                    "timestamp": datetime.now().isoformat()
                })
                continue
            
            print(f"  → Extraindo informações estruturadas...")
            prompt = f"""
            Analise a seguinte petição jurídica e extraia todas as informações estruturadas:

            {petition_text}

            Extraia:
            1. Jurisdição (tribunal, vara, estado)
            2. Tipo de ação
            3. Dados dos autores (nome, CPF, email, endereço completo com cidade, estado e CEP)
            4. Dados dos réus (nome, CNPJ, endereço completo com cidade, estado e CEP)
            
            Para cada parte:
            - Identifique se é pessoa física (type: "person") ou jurídica (type: "organization")
            - Classifique o papel como "autor" ou "ré"
            - Extraia todos os identificadores (CPF/CNPJ)
            - Extraia contatos (email, telefone)
            - Extraia endereços completos com tipo (residential, headquarters, etc)
            """
            
            response = agent.run(prompt)
            
            result = {
                "filename": pdf_file.name,
                "extraction": response.content.model_dump(),
                "timestamp": datetime.now().isoformat(),
                "success": True
            }
            
            all_results.append(result)
            print(f"  ✓ Processado com sucesso")
            
        except Exception as e:
            print(f"  ❌ Erro: {e}")
            all_results.append({
                "filename": pdf_file.name,
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "success": False
            })
        
        print()
    
    output_path = Path(output_file)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print("=" * 80)
    print("PROCESSAMENTO CONCLUÍDO")
    print("=" * 80)
    
    success_count = sum(1 for r in all_results if r.get("success", False))
    error_count = len(all_results) - success_count
    
    print(f"\nEstatísticas:")
    print(f"  - Total de PDFs: {len(pdf_files)}")
    print(f"  - Sucessos: {success_count}")
    print(f"  - Erros: {error_count}")
    print(f"\nResultados salvos em: {output_path.absolute()}")
    
    first_success = next((r for r in all_results if r.get("success", False)), None)
    if first_success:
        print("\n" + "-" * 80)
        print("Exemplo de resultado (primeiro arquivo processado com sucesso):")
        print("-" * 80)
        print(f"Arquivo: {first_success['filename']}")
        print(json.dumps(first_success['extraction'], indent=2, ensure_ascii=False))
    
    print("\n" + "=" * 80)


def main():
    groq_api_key = ""
    if not groq_api_key:
        print("❌ Erro: A variável de ambiente GROQ_API_KEY não está configurada.")
        print("Por favor, configure com: export GROQ_API_KEY='sua-chave-aqui'")
        return
    
    dataset_path = "dataset"
    output_file = "resultados_dataset.json"
    model = "llama-3.3-70b-versatile"
    
    process_dataset_folder(
        dataset_path=dataset_path,
        groq_api_key=groq_api_key,
        output_file=output_file,
        model=model
    )


if __name__ == "__main__":
    main()