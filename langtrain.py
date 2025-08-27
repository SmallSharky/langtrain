#!/bin/python3






import argparse
import sys
import os
# import markdown
import enum
import json
import random
import typing
import pydantic
import ollama
import traceback
from rich.console import Console
from rich.markdown import Markdown

console = Console()

from enum_by_name import EnumByName


class AppConfig(pydantic.BaseModel):
    llm_model: str = "llama3:8b"

    @classmethod
    def from_file(cls, fpath: str) -> 'AppConfig':
        with open(fpath, 'r') as f:
            data = json.load(f)
        return cls(**data)

    def save_to_file(self, fpath: str):
        with open(fpath, 'w') as f:
            json.dump(self.model_dump(), f, indent=2)

def getDefaultConfigPath() -> str:
    home = os.path.expanduser("~")
    configDir = os.path.join(home, '.config', 'langtrain')
    if not os.path.exists(configDir):
        os.makedirs(configDir)
    return os.path.join(configDir, 'config.json')

def getAppConfig() -> AppConfig:
    configPath = getDefaultConfigPath()
    if not os.path.exists(configPath):
        # Create default config
        defaultConfig = AppConfig()
        with open(configPath, 'w') as f:
            json.dump(defaultConfig.model_dump(), f, indent=2)
    return AppConfig.from_file(configPath)

class WordKind(str, EnumByName):
    UNKNOWN = 0
    NOUN = 1
    VERB = 2
    ADJECTIVE = 3
    ADVERB = 4
    PRONOUN = 5
    PREPOSITION = 6
    CONJUNCTION = 7
    AUXILIARY_VERB = 8
    MODAL_VERB = 9
    INTERJECTION = 10
    DETERMINER = 11
    PARTICLE = 12


knownLanguages = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'fi': 'Finnish',
    'ee': 'Estonian',
    'lv': 'Latvian',
    'lt': 'Lithuanian',
    'sv': 'Swedish',
    'no': 'Norwegian',
    'da': 'Danish',
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'rs': 'Serbian',
    'pl': 'Polish',
    'cz': 'Czech',
    'sk': 'Slovak',
    'hu': 'Hungarian',
    'ro': 'Romanian',
    'bg': 'Bulgarian',
    'tr': 'Turkish',
    'el': 'Greek',
    'he': 'Hebrew',
    'zh': 'Chinese',
    'ja': 'Japanese',
    'ko': 'Korean',
    'ar': 'Arabic',
    'hi': 'Hindi',
    # Add more languages as needed
}


def getLanguageByCodeOrName(codeOrName: str) -> str:
    codeOrNameLower = codeOrName.lower()
    if codeOrNameLower in knownLanguages:
        return knownLanguages[codeOrNameLower]
    if codeOrNameLower.title() in knownLanguages.values():
        return codeOrNameLower.title()
    raise ValueError(f"Unknown language code or name: {codeOrName}")


def getLanguageCode(codeOrName: str) -> str:
    codeOrNameLower = codeOrName.lower()
    if codeOrNameLower in knownLanguages:
        return codeOrNameLower
    inverseLangMap = {v.lower(): k for k, v in knownLanguages.items()}
    if codeOrNameLower in inverseLangMap:
        return inverseLangMap[codeOrNameLower]
    raise ValueError(f"Unknown language code or name: {codeOrName}")

# class Word:
#     def __init__(self, original: str, context: str, description: str, basicForm: str|None = None, kind: WordKind|None = None ):
#         self.original = original
#         self.context = context
#         self.description = description
#         self.basicForm = basicForm if basicForm is not None else self._determineBasic()
#         self.kind =  kind if kind is not None else self._determineKind()

#     def _determineKind(self) -> WordKind:
#         pass

#     def _determineBasic(self) -> str:
#         pass

### Example word data
# {
#     "original": "suspicious",
#     "description": "Suspicious means having or showing a cautious or questioning attitude about something or someone, often because it seems doubtful or potentially harmful. It implies a feeling of unease or distrust.",
#     "kind": "adjective",
#     "example": "The detective found the salesman’s nervous behavior and evasive answers **suspicious**, leading him to investigate further.",
#     "translations": {
#         "es": ["sospechoso"],
#         "fr": ["suspect"],
#         "de": ["verdächtig"],
#         "ru": ["подозрительный"]
#     }
# }
class WordModel(pydantic.BaseModel):
    original: str
    example: str | None = None
    description: str | None = None
    basicForm: str | None = None
    kind: WordKind | None = None
    # Translations - a map of language code to translation(s)
    translations: dict[str, list[str]|str] | None = None

    def validateTranslation(self, lang: str, translation: str) -> bool:
        if self.translations and lang in self.translations:
            existing =  self.translations[lang]
            if isinstance(existing, list):
                existing = [t.lower() for t in existing]
                return translation.lower() in existing
            return translation.lower() == existing.lower()
        return False


class WordTrainingModel(WordModel):
    _repeats: int = 0

class LessonMode(enum.Enum):
    WORDS = 1
    PHRASES = 2
    MISSING = 3
    THEORY = 4



class LessonScenario:
    def __init__(self, f, nativeLanguage: str):
        # markdown.markdownFromFile(f)
        self.lessonInfo = json.load(f)
        # Get language by code or name matching in knownLanguages
        langCode = self.lessonInfo.get('language', 'en').lower()
        self.language = getLanguageByCodeOrName(langCode)
        self.nativeLanguage = getLanguageByCodeOrName(nativeLanguage)
        self.words = self._prepareWords()

    def _prepareWords(self) -> typing.List[WordModel]:
        # wordData may be either a map or str
        words = self.lessonInfo.get('words', [])
        return [WordModel(**wordData) if isinstance(wordData, dict) else WordModel(original=wordData, context='', description='') for wordData in words ]

    def isOngoing(self) -> bool:
        raise NotImplementedError(f'A child class of {type(self).__name__} must implement this method.')

    def step(self):
        raise NotImplementedError(f'A child class of {type(self).__name__} must implement this method.')

class LessonScenarioWords(LessonScenario):
    def __init__(self, f, nativeLanguage: str):
        super().__init__(f, nativeLanguage)
        lessonFileName: str = f.name

        wordsCacheFile: str = lessonFileName.replace('.json', '.words-cache.json')
        try:
            with open(wordsCacheFile, 'r') as wf:
                self.wordsCache = json.load(wf)
                self.translations = {word['original']: word['translations'] for word in self.wordsCache.get('words', [])}
        except (json.JSONDecodeError, FileNotFoundError):
            console.print(f"No valid words cache found at {wordsCacheFile}, starting fresh.")
            self.wordsCache = {"words": []}
            self.translations = {}

        self.repeatsRequired = 3 # TODO: make configurable
        self.trainingWords = [WordTrainingModel(**self._withTranslation(word, self.nativeLanguage).model_dump()) for word in self.words]
        self.lastWord: WordTrainingModel | None = None
        with open(wordsCacheFile, 'w') as wf:
            json.dump({'words': [{'original': key, 'translations': value} for key, value in self.translations.items()]}, wf, indent=2)



    def isOngoing(self) -> bool:
        return any(wordData._repeats < self.repeatsRequired if hasattr(wordData, '_repeats') else True for wordData in self.trainingWords)

    def step(self):
        # Select a word that needs more practice
        wordsNeedingPractice = [word for word in self.trainingWords if word._repeats < self.repeatsRequired and word != self.lastWord]
        wordWeights = [self.repeatsRequired - word._repeats for word in wordsNeedingPractice]
        if not wordsNeedingPractice:
            console.print("Congratulations! You've completed the lesson.")
            return
        word = random.choices(wordsNeedingPractice, weights=wordWeights, k=1)[0]

        # Ask the user to translate the word
        userAnswer = input(f"Translate the word '{word.original}': ").strip()
        correctTranslation = self._obrainTranslation(word, self.nativeLanguage)
        if self._validateAnswer(word, userAnswer):
            # Emoji checkmark 2713 and the word correct
            console.print(f"✔ Correct!")
            word._repeats += 1
        else:
            console.print(Markdown(f"✘ Incorrect. The correct translation is '{', '.join(correctTranslation)}'."))

            if word.example: console.print(Markdown(f"Example: {word.example}"))
            if word.description: console.print(Markdown(f"Description: {word.description}"))
        self.lastWord = word

    def _validateAnswer(self, word: WordTrainingModel, answer: str) -> bool:
        # Let's use a language model to validate the answer
        # As a shortcut, first we check if the answer matches exactly
        # correctTranslation = self._obrainTranslation(word, getLanguageCode(self.nativeLanguage))
        if word.validateTranslation(getLanguageCode(self.nativeLanguage), answer):
            return True
        prompt = f"Is the translation '{answer}' in {self.language} correct for the word '{word.original}' in the language '{self.nativeLanguage}'? Following translations are given in the lesson material: {'; '.join(word.translations.get(getLanguageCode(self.nativeLanguage), []))}. Valid translation should be a word in {self.nativeLanguage} ONLY. Answer with 'yes' or 'no'."
        with console.status("Thinking...", spinner="moon"):
            model = Application.get().config.llm_model
            response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
            responseContent = response['message']['content']

        console.print(Markdown(f"🤖: {responseContent.strip()}"))
        return 'yes' in responseContent.strip().lower()

    def _withTranslation(self, word: WordModel, targetLanguage: str) -> WordModel:
        # console.print(Markdown(f"Obtaining translation for **{word.original}** to **{targetLanguage}**..."))
        translation = self._obrainTranslation(word, getLanguageCode(targetLanguage))
        wordWithTranslation = WordModel(**word.model_dump())
        if wordWithTranslation.translations is None:
            wordWithTranslation.translations = {}
        wordWithTranslation.translations[targetLanguage] = translation
        return wordWithTranslation

    def _obrainTranslationWithLLM(self, word: WordModel, targetLanguage: str) -> str:
        # console.print(Markdown(f"Obtaining translation for **{word.original}** to **{targetLanguage}** using LLM..."))
        languageName = getLanguageByCodeOrName(targetLanguage)
        prompt = f"Translate the word '{word.original}' from {self.language} to {languageName}. Respond with just the translated word or nothing in case if you don't know."
        with console.status("Translating...", spinner="clock"):
            model = Application.get().config.llm_model
            response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
            responseContent = response['message']['content']
        console.print(Markdown(f"🤖: {word.original} (**{getLanguageCode(self.language)}**) - {responseContent.strip()} (**{getLanguageCode(targetLanguage)}**)"))
        # Save to cache
        if not hasattr(self, 'translations'):
            self.translations = {}
        if word.original not in self.translations:
            self.translations[word.original] = {}
        self.translations[word.original][getLanguageCode(targetLanguage)] = responseContent.strip().lower()
        return responseContent.strip().lower()

    def _obrainTranslation(self, word: WordModel, targetLanguage: str) -> str:
        # First check if we have a translation
        languageCode = getLanguageCode(targetLanguage)
        if word.translations and languageCode in word.translations:
            return word.translations[languageCode]
        # Check if we have it in the cache
        if hasattr(self, 'translations') and word.original in self.translations:
            cachedTranslations = self.translations[word.original]
            if isinstance(cachedTranslations, dict) and languageCode in cachedTranslations:
                return cachedTranslations[languageCode]
        # If not, use LLM to get a translation
        return self._obrainTranslationWithLLM(word, targetLanguage)

def lessonScenarioFactory(mode: LessonMode, f, nativeLanguage: str) -> LessonScenario:
    if mode == LessonMode.WORDS:
        return LessonScenarioWords(f, nativeLanguage)
    else:
        raise NotImplementedError(f"Lesson mode {mode} not implemented yet.")

class Application:
    def __init__(self):
        parser = argparse.ArgumentParser(description='Language training assistant.')

        parser.add_argument(
            '--open', '-o', type=argparse.FileType('r'), required=True,
            help='The file to take the lesson information from.')
        parser.add_argument(
            '--mode', '-m', type=str, required=True,
            help='Training mode.', choices=[mode.name.lower() for mode in LessonMode]
        )
        parser.add_argument(
            '--lang', '--language', '-l', type=str,
            help='Your native language. Used for communication and training.',
            default='en'
        )
        self.args = parser.parse_args()
        self.config = getAppConfig()

    @classmethod
    def get(cls):
        if not hasattr(cls, '_instance'):
            cls._instance = Application()
        return cls._instance

    def run(self):
        lesson = lessonScenarioFactory(LessonMode[self.args.mode.upper()], self.args.open, self.args.lang)
        try:
            self.printWelcome()
            while lesson.isOngoing():
                lesson.step()
        except KeyboardInterrupt:
            print("\nExiting the lesson.")
        except Exception as e:
            print(f"An error occurred: {e}, backtrace:\n{traceback.format_exc()}")

    def printWelcome(self):
        console.print(Markdown(f"Welcome to LangTrain!"))
        console.print(Markdown(f"Your native language is set to **{getLanguageByCodeOrName(self.args.lang)}**."))
        console.print(Markdown(f"Starting lesson in mode **{self.args.mode}**."))
        console.print(Markdown("Press Ctrl+C to exit at any time."))
        console.print(Markdown("Let's begin!"))
        console.rule()





if __name__ == "__main__":
    app = Application.get()
    app.run()
