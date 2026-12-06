import unittest

from engines.whisper_cpp import parse_whisper_cpp_full_json


class WhisperCppJsonTests(unittest.TestCase):
    def test_merges_bpe_tokens_into_words_using_millisecond_offsets(self):
        payload = """{
          "result":{"language":"de"},
          "transcription":[{"tokens":[
            {"text":" Hallo","offsets":{"from":100,"to":280}},
            {"text":" Welt","offsets":{"from":300,"to":520}},
            {"text":"!","offsets":{"from":520,"to":560}},
            {"text":" [_EOT_]","offsets":{"from":560,"to":560}}
          ]}]
        }"""
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual(result.backend, "whisper.cpp-local")
        self.assertEqual(result.language, "de")
        self.assertEqual([w.text for w in result.words], ["Hallo", "Welt!"])
        self.assertAlmostEqual(result.words[0].start_seconds, 0.1)
        self.assertAlmostEqual(result.words[1].end_seconds, 0.56)

    def test_merges_tokens_without_whitespace_into_one_word(self):
        payload = '{"transcription":[{"tokens":[{"text":" inter","offsets":{"from":10,"to":50}},{"text":"national","offsets":{"from":50,"to":100}}]}]}'
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual([w.text for w in result.words], ["international"])

    def test_rejects_missing_or_invalid_token_timestamps(self):
        with self.assertRaisesRegex(ValueError, "Zeitmarken"):
            parse_whisper_cpp_full_json('{"transcription":[{"tokens":[{"text":" hi"}]}]}', "en")
        with self.assertRaisesRegex(ValueError, "JSON"):
            parse_whisper_cpp_full_json("{oops", "en")

    def test_rejects_oversized_json_and_no_words(self):
        with self.assertRaisesRegex(ValueError, "16 MiB"):
            parse_whisper_cpp_full_json(" " * (16 * 1024 * 1024 + 1), "en")
        with self.assertRaisesRegex(ValueError, "keine verwertbaren"):
            parse_whisper_cpp_full_json('{"transcription":[{"tokens":[]}]}', "en")


if __name__ == "__main__":
    unittest.main()
