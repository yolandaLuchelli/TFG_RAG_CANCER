"""
Gestión de usuarios (registro, login) e historial de conversaciones en SQLite.

Este módulo hace todas las consultas SQL, para que streamlit_app.py
solo tenga que llamar a sus funciones sin escribir SQL directamente.
"""

import sqlite3
import re
from pathlib import Path
from datetime import datetime
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

# Ruta del archivo de base de datos, siempre en la misma carpeta que este script para que funcione independientemente de desde dónde se ejecute.
DB_PATH = Path(__file__).resolve().parent / "users.db"

# Instancia única del hasher de Argon2id(algoritmo para convertir una contraseña en un "hash" (una cadena de caracteres irreversible) antes de guardarla)
ph = PasswordHasher()


# Inicialización ----------------------------------------------

def init_db():
    """
    Crea las tablas users y conversations si no existen.
    Debe llamarse una vez al arrancar la aplicación.
    """
    conn = sqlite3.connect(DB_PATH) #abre (o crea si no existe) el archivo users.db
    cursor = conn.cursor() #crea un "cursor", el objeto que realmente ejecuta las órdenes SQL sobre esa conexión.
    cursor.execute("PRAGMA foreign_keys = ON")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # FOREIGN KEY conecta cada conversación con su usuario en la tabla users.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


#  Validación de datos ----------------------------------------------

def is_valid_email(email: str) -> bool:
    """Comprueba que el email tiene un formato razonable."""
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def is_valid_username(username: str) -> bool:
    """El nombre de usuario debe tener entre 3 y 20 caracteres alfanuméricos."""
    return bool(re.match(r"^[a-zA-Z0-9_]{3,20}$", username))


def is_valid_password(password: str) -> bool:
    """La contraseña debe tener al menos 8 caracteres."""
    return len(password) >= 8


# Registro y login ----------------------------------------------

def register_user(username: str, email: str, name: str, password: str) -> tuple[bool, str]:
    """
    Registra un nuevo usuario en la base de datos.
    Devuelve una tupla (éxito, mensaje) para que la interfaz pueda mostrar feedback claro al usuario.
    """
    if not is_valid_username(username):
        return False, "El nombre de usuario debe tener entre 3 y 20 caracteres alfanuméricos."
    if not is_valid_email(email):
        return False, "El correo electrónico no es válido."
    if not name.strip():
        return False, "El nombre no puede estar vacío."
    if not is_valid_password(password):
        return False, "La contraseña debe tener al menos 8 caracteres."

    password_hash = ph.hash(password)

    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        # Los placeholders ? evitan inyección SQL: SQLite trata los valores como datos, no como código ejecutable.
        cursor.execute(
            "INSERT INTO users (username, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (username, email, name.strip(), password_hash, datetime.now().isoformat())
        )
        conn.commit()
        return True, "Cuenta creada correctamente. Ya puedes iniciar sesión."
    except sqlite3.IntegrityError as e:
        # IntegrityError se lanza cuando se viola la restricción UNIQUE.
        if "username" in str(e):
            return False, "Ese nombre de usuario ya está en uso."
        elif "email" in str(e):
            return False, "Ya existe una cuenta con ese correo electrónico."
        return False, "No se ha podido crear la cuenta."
    finally:
        conn.close()


def login_user(username: str, password: str) -> dict | None:
    """
    Comprueba las credenciales y devuelve los datos del usuario si son correctas.
    Devuelve None si el usuario no existe o la contraseña no coincide.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")

    cursor.execute(
        "SELECT id, username, email, name, password_hash FROM users WHERE username = ?",
        (username,)
    )
    # fetchone() devuelve una sola fila (la primera que coincide), o None.
    # Diferencia con fetchall(), que devolvería todas las filas como lista.
    row = cursor.fetchone()
    conn.close()

    # No diferenciamos "usuario inexistente" de "contraseña incorrecta" para no revelar a un atacante qué usernames están registrados.
    if row is None:
        return None

    user_id, username, email, name, password_hash = row

    # ph.verify extrae la sal del hash guardado, rehashea la contraseña introducida con esa misma sal y compara. 
    # Lanza VerifyMismatchError si no coinciden.
    try:
        ph.verify(password_hash, password)
        return {
            "id": user_id,
            "username": username,
            "email": email,
            "name": name,
        }
    except VerifyMismatchError:
        return None


# Historial de conversaciones ----------------------------------------------

def save_message(user_id: int, role: str, question: str, answer: str):
    """Guarda una pregunta y su respuesta en el historial."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute(
            "INSERT INTO conversations (user_id, role, question, answer, timestamp) VALUES (?, ?, ?, ?, ?)",
            (user_id, role, question, answer, datetime.now().isoformat())
        )
        conn.commit()
    finally:
        conn.close()

def load_history(user_id: int) -> list[dict]:
    """Devuelve todas las conversaciones del usuario, ordenadas de antiguo a reciente."""

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute(
            "SELECT role, question, answer, timestamp FROM conversations WHERE user_id = ? ORDER BY id ASC",
            (user_id,)
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    return [
        {"role": r, "question": q, "answer": a, "timestamp": t}
        for r, q, a, t in rows
    ]

def clear_history(user_id: int):
    """Borra todo el historial de conversaciones del usuario indicado."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
        conn.commit()
    finally:
        conn.close()