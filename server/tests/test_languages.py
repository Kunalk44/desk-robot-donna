"""Hindi and Punjabi (Settings > Rocky > Languages): which language he hears, his name in Devanagari and Gurmukhi,
sentences that end in a danda, and the prompt telling him to answer in kind. No speech model needed."""

import unittest
from unittest import mock

from brain import config, ears, mouth, personality, settings, thinking


class LanguageTests(unittest.TestCase):
    def test_pick_language(self):
        self.assertEqual(ears.pick_language({"en": 0.9, "hi": 0.05}), "en")
        self.assertEqual(ears.pick_language({"en": 0.23, "hi": 0.5, "ur": 0.2}), "hi")
        self.assertEqual(ears.pick_language({"en": 0.4, "hi": 0.2, "ur": 0.15, "pa": 0.1}), "hi")   # together
        self.assertEqual(ears.pick_language({"fr": 0.9, "en": 0.05}), "en")    # only what he speaks counts

    def test_wake_word_in_every_script(self):
        with mock.patch.object(config, "MULTILINGUAL", True), \
                mock.patch.object(config, "WAKE_PHRASES_HI", ["हे रॉकी", "ਹੇ ਰੌਕੀ"]), \
                mock.patch.object(ears, "_WAKE_RE", None):
            ears._WAKE_RE = ears._wake_pattern()
            try:
                self.assertEqual(ears.strip_wake_word("हे रॉकी, आज मौसम कैसा है?"), (True, "आज मौसम कैसा है?"))
                self.assertEqual(ears.strip_wake_word("हे रॉकी। आज दिनर में क्या बनाएं?"),
                                 (True, "आज दिनर में क्या बनाएं?"))
                self.assertEqual(ears.strip_wake_word("ਹੇ ਰੌਕੀ, ਕੀ ਹਾਲ ਹੈ?"), (True, "ਕੀ ਹਾਲ ਹੈ?"))
                self.assertEqual(ears.strip_wake_word("Hey Rocky, what time is it?"), (True, "what time is it?"))
                self.assertFalse(ears.strip_wake_word("हे रॉकीज़ अच्छा")[0])     # a longer word isn't his name
                self.assertFalse(ears.strip_wake_word("आज मौसम कैसा है?")[0])
            finally:
                ears._WAKE_RE = ears._wake_pattern()

    def test_english_only_ignores_devanagari_name(self):
        with mock.patch.object(config, "MULTILINGUAL", False):
            self.assertFalse(ears._wake_pattern().search("हे रॉकी, आज मौसम कैसा है?"))

    def test_danda_ends_a_sentence(self):
        self.assertEqual(thinking._SENTENCE_END.split("सवाल: वीकेंड क्या है? काम नहीं। आसान।"),
                         ["सवाल: वीकेंड क्या है?", "काम नहीं।", "आसान।"])
        self.assertEqual(mouth.clean_for_tts("काम ख़त्म।"), "काम ख़त्म।")      # no "." added after a danda

    def test_prompt_only_with_languages_on(self):
        with mock.patch.object(config, "MULTILINGUAL", False):
            self.assertEqual(personality._languages(), "")
        with mock.patch.object(config, "MULTILINGUAL", True):
            text = personality._languages()
        self.assertIn("Hindi gets Hindi, written in Devanagari", text)
        self.assertIn("Punjabi gets Punjabi, written in Gurmukhi", text)
        self.assertIn('"Amaze!", "Fist my bump!"', text)             # his own words stay English
        self.assertIn("हाँ हाँ हाँ", text)                               # tripled for feeling, as in English
        self.assertIn("never आप", text)
        with mock.patch.object(config, "MULTILINGUAL", True):
            other = personality._languages(rocky=False)            # a dashboard character keeps its own voice
        self.assertIn("Punjabi gets Punjabi", other)
        self.assertNotIn("Hindi example replies", other)

    def test_language_note(self):
        with mock.patch.object(config, "MULTILINGUAL", True):
            self.assertIn("Punjabi in Gurmukhi", personality.language_note("तुसीं की हाल है?"))
            self.assertIn("Hindi in Devanagari", personality.language_note("ਕੀ ਹਾਲ ਹੈ?"))
            self.assertEqual(personality.language_note("What time is it?"), "")
        with mock.patch.object(config, "MULTILINGUAL", False):
            self.assertEqual(personality.language_note("आज मौसम कैसा है?"), "")

    def test_setting(self):
        self.assertEqual(settings.SCHEMA["rocky"]["languages"][0], "en")      # English only unless switched on
        self.assertEqual(config.STT_REVISIONS["small"], "536b0662742c02347bc0e980a01041f333bce120")


if __name__ == "__main__":
    unittest.main()
