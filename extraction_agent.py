from typing import List, Optional
from pydantic import BaseModel, Field
from agno.agent import Agent
from agno.models.groq import Groq

class Jurisdiction(BaseModel):
    court_name: str = Field(description="Nome do tribunal (ex: TJ-BA)")
    court_section: Optional[str] = Field(default=None, description="Seção do tribunal (ex: Vara Cível)")
    state: str = Field(description="Estado (sigla)")


class Document(BaseModel):
    jurisdiction: Jurisdiction
    case_type: str = Field(description="Tipo de ação judicial")


class Identifiers(BaseModel):
    cpf: Optional[str] = Field(default=None, description="CPF da pessoa física")
    cnpj: Optional[str] = Field(default=None, description="CNPJ da pessoa jurídica")


class Contacts(BaseModel):
    email: Optional[str] = Field(default=None, description="Email")
    phone: Optional[str] = Field(default=None, description="Telefone")


class Address(BaseModel):
    type: str = Field(description="Tipo de endereço (residential, headquarters, etc)")
    full: str = Field(description="Endereço completo")
    city: str = Field(description="Cidade")
    state: str = Field(description="Estado (sigla)")
    postal_code: str = Field(description="CEP")


class Party(BaseModel):
    type: str = Field(description="Tipo: 'person' ou 'organization'")
    role: str = Field(description="Papel: 'autor' ou 'ré'")
    name: str = Field(description="Nome da parte")
    identifiers: Identifiers
    contacts: Optional[Contacts] = Field(default=None)
    addresses: List[Address] = Field(default_factory=list)


class Parties(BaseModel):
    plaintiffs: List[Party] = Field(default_factory=list, description="Autores")
    defendants: List[Party] = Field(default_factory=list, description="Réus")


class PetitionData(BaseModel):
    document: Document
    parties: Parties


def create_extraction_agent(groq_api_key: str, model: str = "llama-3.3-70b-versatile") -> Agent:
    agent = Agent(
        name="Extrator de Petições Jurídicas",
        model=Groq(
            id=model,
            api_key=groq_api_key
        ),
        description="""
        Você é um especialista em análise de petições jurídicas brasileiras.
        Sua tarefa é extrair informações estruturadas de petições, incluindo:
        - Jurisdição e tipo de ação
        - Dados das partes (autores e réus)
        - Identificadores (CPF/CNPJ)
        - Endereços e contatos
        
        Seja preciso e extraia todas as informações disponíveis no texto.
        """,
        output_schema=PetitionData
    )
    return agent