import numpy as np
import pandas as pd

rng = np.random.default_rng(seed=42)

def generate_data(n_samples=1_000_000, filename="people_data.csv"):

    # Gender
    genders = np.array(["male", "female"])
    gender = rng.choice(genders, size=n_samples)

    # Age
    age = rng.integers(18, 66, size=n_samples)

    # Profession
    professions = np.array([
        "engineer", "teacher", "doctor", "student", "artist",
        "manager", "accountant", "software_dev"
    ])
    profession = rng.choice(professions, size=n_samples)

    # Base salaries by profession
    base_salary = {
        "student": 10000,
        "artist": 40000,
        "teacher": 50000,
        "accountant": 60000,
        "engineer": 80000,
        "software_dev": 100000,
        "manager": 120000,
        "doctor": 180000
    }
    base = np.vectorize(base_salary.get)(profession)

    # Add noise (normal distribution)
    salary = base + rng.normal(0, 10000, size=n_samples)
    salary = salary.clip(8000, 250000)

    # Experience (0 -> age-18)
    experience = np.maximum(0, age - 18 - rng.integers(0, 5, size=n_samples))

    # Build DataFrame
    df = pd.DataFrame({
        "gender": gender,
        "age": age,
        "profession": profession,
        "salary": salary.astype(int),
        "experience": experience.astype(int)
    })

    df.to_csv(filename, index=False)
    print(f"Generated {n_samples:,} rows → {filename}")

# Run it
generate_data()
