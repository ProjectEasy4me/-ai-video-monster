import unittest

from engines.prompt_engine import parse_prompt


class PromptEngineTests(unittest.TestCase):
    def test_unavailable_aspect_ratios_are_reported_instead_of_silently_ignored(self):
        for prompt, ratio in (("Ausgabe im 21:9-Format", "21:9"), ("Video in 5 : 4", "5:4"), ("2.35:1 widescreen", "2.35:1")):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertTrue(any(ratio in item for item in result["unsupported"]))

    def test_reverse_playback_adds_safe_video_and_audio_filters(self):
        for prompt in ("Video rückwärts abspielen", "Reverse video clip"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("reverse", result["video_filters"])
                self.assertIn("areverse", result["audio_filters"])
                self.assertFalse(result["unsupported"])

    def test_reverse_video_can_be_combined_with_muting(self):
        result = parse_prompt("Video rückwärts abspielen und Ton entfernen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("reverse", result["video_filters"])
        self.assertTrue(result["remove_audio"])
        self.assertEqual(result["audio_filters"], [])
        self.assertFalse(result["unsupported"])

    def test_unavailable_greenscreen_compositing_is_reported(self):
        for prompt in ("Greenscreen entfernen", "Chroma key einsetzen"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertIn("Greenscreen- und Chroma-Key-Compositing", result["unsupported"])

    def test_unavailable_watermark_removal_is_reported(self):
        for prompt in ("Wasserzeichen entfernen", "Remove watermark"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertIn("Wasserzeichen entfernen", result["unsupported"])

    def test_unavailable_license_plate_blurring_is_reported(self):
        for prompt in ("Kennzeichen unkenntlich machen", "Blur license plate"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                expected_status = "partial" if prompt == "Blur license plate" else "unsupported"
                self.assertEqual(result["status"], expected_status)
                self.assertIn("Kennzeichen unkenntlich machen", result["unsupported"])

    def test_sporty_vehicle_prompt_adds_local_color_grading(self):
        result = parse_prompt("BMW M4 GTS aggressiver Look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])
        self.assertIn("Sportlicher Fahrzeug-Kontrast", result["recognized"])
        self.assertTrue(any(f.startswith("colorbalance=") for f in result["video_filters"]))
        self.assertFalse(result["unsupported"])

    def test_supercar_edit_is_recognized(self):
        result = parse_prompt("Supercar-Edit")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])

    def test_warm_color_temperature_preset(self):
        result = parse_prompt("Bitte wärmerer Farbton und warmes Licht")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Warmer Farbton", result["recognized"])
        self.assertIn(
            "colorbalance=rs=0.08:gs=0.01:bs=-0.08:rm=0.05:gm=0.00:bm=-0.05",
            result["video_filters"],
        )

    def test_cool_color_temperature_preset(self):
        result = parse_prompt("Mach den Look kühler")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Kühler Farbton", result["recognized"])
        self.assertIn(
            "colorbalance=rs=-0.06:gs=0.00:bs=0.08:rm=-0.04:gm=0.00:bm=0.05",
            result["video_filters"],
        )

    def test_conflicting_color_temperature_requests_are_rejected(self):
        result = parse_prompt("wärmer und kühler")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Farblooks im selben Auftrag widersprechen sich",
            result["unsupported"],
        )

    def test_existing_black_and_white_prompt_still_works(self):
        result = parse_prompt("Bitte schwarz-weiß machen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hue=s=0", result["video_filters"])

    def test_conflicting_output_resolutions_are_rejected(self):
        result = parse_prompt("Bitte in 720p und 1080p exportieren")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Widersprüchliche Ausgabeauflösungen: 720p und 1080p gleichzeitig angefordert",
            result["unsupported"],
        )
        self.assertEqual((result["width"], result["height"]), (1080, 1920))

    def test_conflicting_resolutions_report_one_diagnostic_only(self):
        result = parse_prompt("Bitte in 720p und 1080p exportieren")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(
            result["unsupported"],
            ["Widersprüchliche Ausgabeauflösungen: 720p und 1080p gleichzeitig angefordert"],
        )

    def test_720p_and_1080p_are_each_supported_individually(self):
        hd = parse_prompt("Exportiere in 720p")
        full_hd = parse_prompt("Exportiere in 1080p")
        self.assertEqual(hd["status"], "ready")
        self.assertEqual((hd["width"], hd["height"]), (720, 1280))
        self.assertEqual(full_hd["status"], "ready")
        self.assertEqual((full_hd["width"], full_hd["height"]), (1080, 1920))

    def test_landscape_prompt_selects_16_by_9(self):
        result = parse_prompt("Bitte im Querformat 16:9 exportieren")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1920, 1080))
        self.assertIn("Querformat 16:9", result["recognized"])

    def test_conflicting_output_aspect_ratios_are_rejected(self):
        result = parse_prompt("Exportiere 9:16 und danach 16:9")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Ausgabe-Seitenverhältnisse im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_generic_landscape_conflicts_with_portrait_aspect_ratio(self):
        for prompt in (
            "Bitte im Querformat exportieren, Seitenverhältnis 4:5",
            "Landscape video mit 9:16",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertIn(
                    "Mehrere unterschiedliche Ausgabe-Seitenverhältnisse im selben Auftrag sind widersprüchlich",
                    result["unsupported"],
                )

    def test_english_landscape_and_portrait_terms_select_correct_aspect(self):
        cases = (
            ("Landscape video", (1920, 1080), "Querformat 16:9"),
            ("Landscape format", (1920, 1080), "Querformat 16:9"),
            ("Landscape", (1920, 1080), "Querformat 16:9"),
            ("Wide format", (1920, 1080), "Querformat 16:9"),
            ("Horizontal", (1920, 1080), "Querformat 16:9"),
            ("Portrait video", (1080, 1920), "Hochformat 9:16"),
            ("Portrait format", (1080, 1920), "Hochformat 9:16"),
            ("Portrait", (1080, 1920), "Hochformat 9:16"),
            ("Vertical", (1080, 1920), "Hochformat 9:16"),
            ("Tall format", (1080, 1920), "Hochformat 9:16"),
        )
        for prompt, dimensions, label in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), dimensions)
                self.assertIn(label, result["recognized"])

    def test_english_landscape_term_conflicts_with_explicit_portrait_ratio(self):
        result = parse_prompt("Landscape video, output 9:16")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("Seitenverhältnisse" in item for item in result["unsupported"]))

    def test_bare_english_landscape_and_portrait_are_conflicting_orientations(self):
        result = parse_prompt("Landscape and portrait")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Ausgabe-Seitenverhältnisse im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_english_square_terms_select_one_to_one(self):
        for prompt in ("Square", "Square video", "Square format"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), (1080, 1080))
                self.assertIn("Quadratformat 1:1", result["recognized"])

    def test_english_vertical_terms_select_nine_sixteen(self):
        for prompt in ("Vertical video", "Vertical format"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), (1080, 1920))
                self.assertIn("Hochformat 9:16", result["recognized"])

    def test_generic_landscape_still_accepts_classic_4_by_3(self):
        result = parse_prompt("Klassisches Querformat 4:3")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1440, 1080))

    def test_repeated_identical_output_aspect_ratio_is_accepted(self):
        result = parse_prompt("Exportiere 9:16 und im Hochformat 9:16")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1080, 1920))

    def test_square_prompt_selects_1_by_1(self):
        result = parse_prompt("Quadratisches Video erstellen")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1080, 1080))

    def test_portrait_remains_default_and_can_be_requested(self):
        result = parse_prompt("Hochformat 9:16")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1080, 1920))

    def test_conflicting_output_resolutions_with_full_hd_alias_are_rejected(self):
        result = parse_prompt("Exportiere in 720p und Full HD 1080p")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Widersprüchliche Ausgabeauflösungen: 720p und 1080p gleichzeitig angefordert",
            result["unsupported"],
        )

    def test_repeated_same_output_resolution_is_accepted(self):
        result = parse_prompt("Exportiere in 720p und 720p")
        self.assertEqual(result["status"], "ready")
        self.assertIn("720p-Ausgabe", result["recognized"])

    def test_unsupported_high_output_resolutions_are_reported(self):
        for prompt in ("Exportiere in 1440p", "Exportiere in 2K", "Exportiere in 4K", "Exportiere in 8K"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertTrue(any("Ausgabe in" in item for item in result["unsupported"]))

    def test_conflicting_frame_rates_are_rejected(self):
        result = parse_prompt("Exportiere mit 24 FPS und danach mit 60 FPS")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Mehrere unterschiedliche Bildraten im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_repeated_identical_frame_rates_are_accepted(self):
        result = parse_prompt("Exportiere mit 30 FPS und 30 FPS")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["fps"], 30)

    def test_fps_before_value_is_parsed(self):
        result = parse_prompt("Exportiere mit fps auf 24")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["fps"], 24)

    def test_english_frames_per_second_is_parsed(self):
        result = parse_prompt("Export at 25 frames per second")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Bildrate wird nur mit 24, 30 oder 60 FPS unterstützt",
            result["unsupported"],
        )

    def test_quality_profiles_select_fixed_crf_values(self):
        cases = (
            ("Exportiere in höchster Qualität", 16),
            ("Use balanced quality", 22),
            ("Bitte kleinere Datei erstellen", 28),
        )
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["crf"], expected)

    def test_conflicting_quality_profiles_are_reported(self):
        result = parse_prompt("Höchste Qualität und kleinere Datei")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Qualitätsprofile im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_repeated_same_quality_profile_is_accepted(self):
        result = parse_prompt("Höchste Qualität, bitte best quality")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["crf"], 16)

    def test_requested_60_fps_is_parsed(self):
        result = parse_prompt("Bitte mit 60 FPS exportieren")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["fps"], 60)

    def test_unsupported_frame_rate_is_reported(self):
        result = parse_prompt("Bitte mit 120 fps exportieren")
        self.assertEqual(result["status"], "unsupported")
        self.assertTrue(any("Bildrate" in item for item in result["unsupported"]))

    def test_rotate_90_right_is_applied_before_crop(self):
        result = parse_prompt("Video 90 Grad rechts drehen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("transpose=1", result["video_filters"])

    def test_rotate_90_left_is_supported_in_english(self):
        result = parse_prompt("rotate 90 counterclockwise")
        self.assertEqual(result["status"], "ready")
        self.assertIn("transpose=2", result["video_filters"])

    def test_english_rotation_accepts_degree_wording(self):
        right = parse_prompt("Rotate video 90 degrees clockwise")
        left = parse_prompt("Rotate video 90° counterclockwise")
        self.assertEqual(right["status"], "ready")
        self.assertIn("transpose=1", right["video_filters"])
        self.assertEqual(left["status"], "ready")
        self.assertIn("transpose=2", left["video_filters"])

    def test_conflicting_rotation_directions_are_reported(self):
        result = parse_prompt("Video 90 Grad nach rechts und 90 Grad nach links drehen")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Bilddrehungen im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )
        self.assertNotIn("transpose=1", result["video_filters"])
        self.assertNotIn("transpose=2", result["video_filters"])

    def test_180_degree_rotation_conflicts_with_90_degree_rotation(self):
        result = parse_prompt("Drehe das Video um 180 Grad und 90 Grad nach rechts")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Bilddrehungen im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )
        self.assertNotIn("transpose=1", result["video_filters"])
        self.assertNotIn("hflip", result["video_filters"])
        self.assertNotIn("vflip", result["video_filters"])

    def test_repeated_identical_180_degree_rotation_is_accepted(self):
        result = parse_prompt("Video um 180 Grad drehen und nochmals um 180 Grad drehen")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("hflip"), 1)
        self.assertEqual(result["video_filters"].count("vflip"), 1)

    def test_repeated_identical_rotation_is_accepted(self):
        result = parse_prompt("Video 90 Grad nach rechts drehen und erneut 90 Grad nach rechts drehen")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("transpose=1"), 1)

    def test_rotate_180_uses_two_safe_flip_filters(self):
        result = parse_prompt("Video um 180 Grad drehen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hflip", result["video_filters"])
        self.assertIn("vflip", result["video_filters"])

    def test_sepia_prompt_adds_color_channel_mixer(self):
        result = parse_prompt("Bitte Sepia Retro-Look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sepia-Retro-Look", result["recognized"])
        self.assertTrue(any(
            item.startswith("colorchannelmixer=")
            for item in result["video_filters"]
        ))

    def test_conflicting_rotation_does_not_claim_mirror_normalization(self):
        result = parse_prompt("um 180 Grad drehen und 90 Grad rechts drehen und horizontal spiegeln")
        self.assertEqual(result["status"], "partial")
        self.assertFalse(any("normalisiert" in item for item in result["recognized"]))

    def test_180_rotation_plus_horizontal_mirror_normalizes_to_vertical(self):
        result = parse_prompt("180 Grad drehen und horizontal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertNotIn("hflip", result["video_filters"])
        self.assertEqual(result["video_filters"].count("vflip"), 1)

    def test_180_rotation_plus_vertical_mirror_normalizes_to_horizontal(self):
        result = parse_prompt("180 Grad drehen und vertikal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("hflip"), 1)
        self.assertNotIn("vflip", result["video_filters"])

    def test_180_rotation_plus_both_mirror_axes_cancels_out(self):
        result = parse_prompt("180 Grad drehen sowie horizontal und vertikal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertNotIn("hflip", result["video_filters"])
        self.assertNotIn("vflip", result["video_filters"])
        self.assertTrue(any("zu keiner Drehung normalisiert" in item for item in result["recognized"]))

    def test_vertical_mirror_does_not_also_flip_horizontally(self):
        result = parse_prompt("Video vertikal spiegeln")
        self.assertIn("vflip", result["video_filters"])
        self.assertNotIn("hflip", result["video_filters"])

    def test_both_mirror_axes_can_be_requested_together(self):
        result = parse_prompt("Video horizontal und vertikal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hflip", result["video_filters"])
        self.assertIn("vflip", result["video_filters"])

    def test_horizontal_mirror_is_still_supported(self):
        result = parse_prompt("Video horizontal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hflip", result["video_filters"])
        self.assertNotIn("vflip", result["video_filters"])

    def test_vertical_flip_prompt_is_recognized(self):
        result = parse_prompt("Vertikal spiegeln")
        self.assertEqual(result["status"], "ready")
        self.assertIn("vflip", result["video_filters"])

    def test_video_fade_in_prompt_is_recognized(self):
        result = parse_prompt("Sanft einblenden mit Fade-in")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_IN_1S", result["video_filters"])

    def test_audio_fade_in_does_not_fade_video(self):
        result = parse_prompt("Bitte Audio Fade-in")
        self.assertIn("AUDIO_FADE_IN_1S", result["audio_filters"])
        self.assertNotIn("fade=t=in:st=0:d=1", result["video_filters"])

    def test_explicit_video_fade_in_is_recognized(self):
        result = parse_prompt("Video Fade-in")
        self.assertIn("VIDEO_FADE_IN_1S", result["video_filters"])

    def test_audio_fade_in_prompt_is_recognized(self):
        result = parse_prompt("Ton einblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("AUDIO_FADE_IN_1S", result["audio_filters"])
        self.assertNotIn("fade=t=in:st=0:d=1", result["video_filters"])

    def test_video_fade_in_duration_is_parsed_and_bounded(self):
        result = parse_prompt("Video 3 Sekunden einblenden")
        self.assertIn("VIDEO_FADE_IN_3S", result["video_filters"])
        too_long = parse_prompt("Video 6 Sekunden einblenden")
        self.assertIn("Fade-Dauer wird nur von 1 bis 5 Sekunden unterstützt", too_long["unsupported"])

    def test_audio_fade_in_duration_is_parsed(self):
        result = parse_prompt("Ton 2 Sekunden einblenden")
        self.assertIn("AUDIO_FADE_IN_2S", result["audio_filters"])

    def test_audio_and_video_fade_in_durations_are_independent(self):
        result = parse_prompt("Video 3 Sekunden einblenden und Ton 2 Sekunden einblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_IN_3S", result["video_filters"])
        self.assertIn("AUDIO_FADE_IN_2S", result["audio_filters"])

    def test_explicit_two_second_video_fade_out(self):
        result = parse_prompt("Video in 2 Sekunden ausblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_OUT_2S", result["video_filters"])

    def test_video_fade_duration_without_in_word_is_parsed(self):
        result = parse_prompt("Video 2 Sekunden ausblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_OUT_2S", result["video_filters"])

    def test_video_and_audio_distinct_fade_durations_are_independent(self):
        cases = (
            ("Video 3 Sekunden ausblenden und Ton 4 Sekunden ausblenden",
             "VIDEO_FADE_OUT_3S", "AUDIO_FADE_OUT_4S"),
            ("Video fade-out in 3 seconds and audio fade-out in 4 seconds",
             "VIDEO_FADE_OUT_3S", "AUDIO_FADE_OUT_4S"),
            ("Audio fade-in in 2 seconds and video fade-in in 3 seconds",
             "VIDEO_FADE_IN_3S", "AUDIO_FADE_IN_2S"),
        )
        for prompt, video_marker, audio_marker in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(video_marker, result["video_filters"])
                self.assertIn(audio_marker, result["audio_filters"])
                self.assertFalse(result["unsupported"])

    def test_video_specific_fade_duration_does_not_change_audio_default(self):
        result = parse_prompt("Video 3 Sekunden ausblenden und Ton ausblenden")
        self.assertIn("VIDEO_FADE_OUT_3S", result["video_filters"])
        self.assertIn("AUDIO_FADE_OUT_1S", result["audio_filters"])

    def test_audio_specific_fade_duration_does_not_change_video_default(self):
        result = parse_prompt("Ton 4 Sekunden ausblenden und Video ausblenden")
        self.assertIn("AUDIO_FADE_OUT_4S", result["audio_filters"])
        self.assertIn("VIDEO_FADE_OUT_1S", result["video_filters"])

    def test_audio_and_video_can_have_distinct_explicit_fade_lengths(self):
        result = parse_prompt("Video 3 Sekunden ausblenden und Ton 4 Sekunden ausblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_OUT_3S", result["video_filters"])
        self.assertIn("AUDIO_FADE_OUT_4S", result["audio_filters"])

    def test_explicit_three_second_audio_fade_out(self):
        result = parse_prompt("Ton 3 Sekunden ausblenden")
        self.assertEqual(result["status"], "ready")
        self.assertIn("AUDIO_FADE_OUT_3S", result["audio_filters"])

    def test_fade_out_over_five_seconds_is_rejected(self):
        result = parse_prompt("Video 6 Sekunden ausblenden")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("1 bis 5 Sekunden" in item for item in result["unsupported"]))

    def test_video_fade_out_prompt_is_recognized(self):
        result = parse_prompt("Video Fade-out")
        self.assertEqual(result["status"], "ready")
        self.assertIn("VIDEO_FADE_OUT_1S", result["video_filters"])
        self.assertNotIn("AUDIO_FADE_OUT_1S", result["audio_filters"])

    def test_audio_fade_out_does_not_fade_video(self):
        result = parse_prompt("Audio Fade-out")
        self.assertEqual(result["status"], "ready")
        self.assertIn("AUDIO_FADE_OUT_1S", result["audio_filters"])
        self.assertNotIn("VIDEO_FADE_OUT_1S", result["video_filters"])

    def test_muting_and_audio_normalization_are_reported_as_conflicting(self):
        result = parse_prompt("Audio normalisieren und Ton entfernen")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertEqual(result["audio_filters"], [])
        self.assertTrue(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_muting_and_volume_adjustment_are_reported_as_conflicting(self):
        result = parse_prompt("Ton entfernen und auf 80 Prozent setzen")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertTrue(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_muting_and_louder_request_are_reported_as_conflicting(self):
        result = parse_prompt("Ton entfernen und Ton lauter machen")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertTrue(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_negated_audio_louder_request_does_not_add_volume_filter(self):
        for prompt in ("Don't make audio louder", "Do not make the sound louder", "Never make volume louder"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
                self.assertNotIn("Ton lauter", result["recognized"])

    def test_explicit_gain_direction_verbs_are_supported_and_negated(self):
        for prompt in ("Increase volume", "Boost the audio", "Raise sound"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=1.5", result["audio_filters"])
        for prompt in ("Do not increase volume", "Never boost the audio", "Don't raise sound"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
                self.assertNotIn("Ton lauter", result["recognized"])

    def test_german_gain_direction_verbs_and_negations(self):
        for prompt in ("Lautstärke erhöhen", "Ton verstärken", "Audio anheben", "Ton hochdrehen", "Lautstärke hochregeln"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=1.5", result["audio_filters"])
        for prompt in ("Ton runterdrehen", "Audio herunterdrehen", "Ton runterregeln"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=0.7", result["audio_filters"])
        for prompt in ("Lautstärke nicht erhöhen", "Ton nie verstärken", "Audio nicht anheben", "Ton nicht hochdrehen", "Lautstärke nie hochregeln", "Audio nicht runterdrehen", "Ton nicht herunterdrehen"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
                self.assertNotIn("Ton lauter", result["recognized"])
        for prompt in ("Lautstärke senken", "Ton reduzieren", "Audio dämpfen"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=0.7", result["audio_filters"])

    def test_muting_and_quieter_request_are_reported_as_conflicting(self):
        result = parse_prompt("Mute and volume down")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertTrue(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_unrelated_percentage_does_not_create_audio_conflict(self):
        result = parse_prompt("Mute and export in 9:16 for a 100 percent cinematic look")
        self.assertFalse(any("gleichzeitig" in item for item in result["unsupported"]))
    def test_audio_loudness_normalization_is_recognized_in_german(self):
        result = parse_prompt("Bitte Ton normalisieren")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Audio-Lautheit normalisieren", result["recognized"])
        self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", result["audio_filters"])

    def test_audio_loudness_normalization_is_recognized_in_english(self):
        result = parse_prompt("Normalize audio")
        self.assertEqual(result["status"], "ready")
        self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", result["audio_filters"])

    def test_negated_audio_normalization_does_not_add_loudnorm(self):
        for prompt in (
            "Ton nicht normalisieren",
            "Audio bitte nicht normalisieren",
            "Lautstärke nie normalisieren",
            "Don't normalize audio",
            "Do not normalise the sound",
            "No loudness normalization",
            "Without audio normalization",
            "Ohne Normalisierung",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertNotIn(
                    "loudnorm=I=-16:TP=-1.5:LRA=11",
                    result["audio_filters"],
                )
                self.assertIn(
                    "Lautheitsnormalisierung ausdrücklich ausgeschlossen",
                    result["recognized"],
                )

    def test_positive_audio_normalization_still_works(self):
        for prompt in ("Ton normalisieren", "Normalize audio", "Loudness normalization"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn(
                    "loudnorm=I=-16:TP=-1.5:LRA=11",
                    result["audio_filters"],
                )
                self.assertNotIn(
                    "Lautheitsnormalisierung ausdrücklich ausgeschlossen",
                    result["recognized"],
                )

    def test_audio_normalization_runs_after_explicit_volume_adjustment(self):
        result = parse_prompt("Ton normalisieren und auf 80 Prozent setzen")
        self.assertEqual(result["status"], "ready")
        self.assertLess(
            result["audio_filters"].index("volume=0.8"),
            result["audio_filters"].index("loudnorm=I=-16:TP=-1.5:LRA=11"),
        )

    def test_audio_normalization_runs_after_relative_volume_adjustment(self):
        result = parse_prompt("Normalize audio and make it louder")
        self.assertEqual(result["status"], "ready")
        self.assertLess(
            result["audio_filters"].index("volume=1.5"),
            result["audio_filters"].index("loudnorm=I=-16:TP=-1.5:LRA=11"),
        )

    def test_audio_normalization_can_be_combined_with_volume_adjustment(self):
        result = parse_prompt("Ton normalisieren und auf 80 Prozent setzen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", result["audio_filters"])
        self.assertIn("volume=0.8", result["audio_filters"])

    def test_explicit_volume_and_bare_relative_direction_conflict(self):
        for prompt in (
            "Lautstärke auf 80 Prozent und lauter",
            "Lautstärke auf 80 Prozent und mach lauter",
            "Lautstärke auf 80 Prozent und mach leiser",
            "Volume 80 percent and louder",
            "Volume 80 percent and make it louder",
            "Volume 80 percent and make it quieter",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("Expliziter Lautstärkewert", " ".join(result["unsupported"]))
                self.assertEqual(result["audio_filters"], [])

    def test_negated_relative_volume_direction_is_not_applied(self):
        for prompt, expected in (
            ("Nicht lauter, sondern leiser", "volume=0.7"),
            ("Not louder, quieter instead", "volume=0.7"),
            ("Nicht leiser, sondern lauter", "volume=1.5"),
            ("Don't make it louder, make it quieter", "volume=0.7"),
            ("Don't make it quieter, make it louder", "volume=1.5"),
            ("Do not make it quieter, make it louder", "volume=1.5"),
            ("No quieter, louder instead", "volume=1.5"),
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["audio_filters"], [expected])
                self.assertFalse(any("widersprechen" in item for item in result["unsupported"]))

    def test_opposite_relative_volume_requests_are_rejected(self):
        for prompt in ("Ton lauter und leiser", "Volume up and volume down"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn(result["status"], ("partial", "unsupported"))
                self.assertEqual(result["audio_filters"], [])
                self.assertTrue(any("nach oben und unten" in item for item in result["unsupported"]))

    def test_conflicting_audio_volume_values_are_rejected(self):
        result = parse_prompt(
            "Lautstärke auf 50 Prozent und Volume auf 120 Prozent"
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertTrue(any(
            "Lautstärkewerte" in item for item in result["unsupported"]
        ))
        self.assertEqual(result["audio_filters"], [])

    def test_repeated_identical_audio_volume_values_are_accepted(self):
        result = parse_prompt(
            "Ton auf 80 Prozent und Lautstärke auf 80 Prozent"
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["audio_filters"].count("volume=0.8"), 1)

    def test_explicit_and_relative_volume_commands_are_rejected_as_conflicts(self):
        for prompt in (
            "Ton auf 80 Prozent und lauter machen",
            "Volume 120% and volume down",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn(
                    "Expliziter Lautstärkewert und relative Lautstärkeänderung widersprechen sich",
                    result["unsupported"],
                )
                self.assertFalse(any(item.startswith("volume=") for item in result["audio_filters"]))

    def test_horizontal_flip_prompts_are_supported(self):
        for prompt in (
            "Video horizontal spiegeln",
            "Flip horizontally",
            "Mirror horizontally",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("hflip", result["video_filters"])
                self.assertIn("Horizontal spiegeln", result["recognized"])

    def test_explicit_audio_volume_percentage(self):
        result = parse_prompt("Ton auf 50 Prozent")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["speed"], 1.0)
        self.assertIn("volume=0.5", result["audio_filters"])
        self.assertIn("Tonlautstärke 50 Prozent", result["recognized"])

    def test_explicit_audio_volume_accepts_full_scale(self):
        result = parse_prompt("Volume 150%")
        self.assertEqual(result["status"], "ready")
        self.assertIn("volume=1.5", result["audio_filters"])

    def test_explicit_audio_volume_rejects_excessive_percentage(self):
        result = parse_prompt("Ton auf 250 Prozent")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Tonlautstärke muss zwischen 0 und 200 Prozent liegen",
            result["unsupported"],
        )

    def test_audio_volume_parser_rejects_overlong_signed_and_decimal_values(self):
        cases = (
            ("Ton auf 1000%", "Tonlautstärke muss zwischen 0 und 200 Prozent liegen"),
            ("Ton auf -10%", "Tonlautstärke muss zwischen 0 und 200 Prozent liegen"),
            ("Ton auf 50,5%", "Tonlautstärke muss als ganze Prozentzahl zwischen 0 und 200 angegeben werden"),
            ("Volume 50.5 percent", "Tonlautstärke muss als ganze Prozentzahl zwischen 0 und 200 angegeben werden"),
        )
        for prompt, diagnostic in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertIn(diagnostic, result["unsupported"])
                self.assertFalse(any(item.startswith("volume=") for item in result["audio_filters"]))

    def test_audio_volume_parser_keeps_zero_and_upper_boundary(self):
        for prompt, expected in (("Ton auf 0%", "volume=0"), ("Ton auf 200%", "volume=2")):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected, result["audio_filters"])

    def test_trim_range_is_parsed(self):
        result = parse_prompt("Schneide von 5 bis 20 Sekunden")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_start_seconds"], 5.0)
        self.assertEqual(result["trim_end_seconds"], 20.0)

    def test_keep_first_seconds_is_parsed_in_english(self):
        result = parse_prompt("keep first 12 seconds")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_start_seconds"], 0.0)
        self.assertEqual(result["trim_end_seconds"], 12.0)

    def test_keep_last_seconds_is_parsed_in_german(self):
        result = parse_prompt("Behalte die letzten 8 Sekunden")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_last_seconds"], 8.0)
        self.assertIsNone(result["trim_end_seconds"])

    def test_keep_last_seconds_is_parsed_in_english(self):
        result = parse_prompt("keep last 12 seconds")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_last_seconds"], 12.0)

    def test_last_seconds_conflict_with_other_trim_range(self):
        result = parse_prompt("Behalte die letzten 8 Sekunden und von 2 bis 10 Sekunden")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("Schnittbereiche" in item for item in result["unsupported"]))

    def test_invalid_trim_range_is_unsupported(self):
        result = parse_prompt("von 20 bis 5 Sekunden")
        self.assertEqual(result["status"], "unsupported")
        self.assertTrue(any("Schnittbereich" in item for item in result["unsupported"]))

    def test_conflicting_trim_ranges_are_reported(self):
        result = parse_prompt("Schneide von 5 bis 20 Sekunden und von 30 bis 40 Sekunden")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Schnittbereiche im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_equivalent_first_seconds_and_zero_based_range_are_not_conflicting(self):
        result = parse_prompt(
            "von 0 bis 10 Sekunden schneiden und die ersten 10 Sekunden behalten"
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_start_seconds"], 0.0)
        self.assertEqual(result["trim_end_seconds"], 10.0)
        self.assertIsNone(result["trim_last_seconds"])
        self.assertFalse(any("Schnittbereiche" in item for item in result["unsupported"]))

    def test_repeated_identical_trim_ranges_are_accepted(self):
        result = parse_prompt("Schneide von 5 bis 20 Sekunden und von 5 bis 20 Sekunden")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_start_seconds"], 5.0)
        self.assertEqual(result["trim_end_seconds"], 20.0)

    def test_numeric_multiplier_with_slower_word_is_rejected_as_ambiguous(self):
        for prompt in ("Video 2x langsamer", "Make the clip 2x slower", "slower by 1.5x", "langsamer um 1,5x", "slower to 1.5x"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertEqual(result["speed"], 1.0)
                self.assertTrue(any("Multiplikator" in item and "mehrdeutig" in item for item in result["unsupported"]))

    def test_explicit_speed_multiplier_still_works(self):
        result = parse_prompt("Bitte 2x schneller")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["speed"], 2.0)

    def test_output_dimensions_are_not_misread_as_speed(self):
        for prompt in ("Exportiere in 1080x1920", "Exportiere in 1920×1080"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["speed"], 1.0)
                self.assertNotIn(
                    "Geschwindigkeit muss zwischen 0,1 und 4,0 liegen",
                    result["unsupported"],
                )

    def test_normal_speed_is_explicitly_supported(self):
        for prompt in ("Normale Geschwindigkeit", "Use normal speed"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["speed"], 1.0)

    def test_numeric_speed_with_unrelated_conjunction_does_not_conflict(self):
        for prompt in (
            "2x schneller und heller",
            "2x schneller and sharpen",
            "Video auf 1,5x beschleunigen und Schwarz-Weiß",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertFalse(any("Geschwindigkeiten" in item for item in result["unsupported"]))
                self.assertIn(result["speed"], (1.5, 2.0))

    def test_numeric_speed_conjoined_with_distinct_direction_conflicts(self):
        for prompt in ("2x und schneller", "1,5x and slower", "schneller und 2x"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn(
                    "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich",
                    result["unsupported"],
                )
                self.assertEqual(result["speed"], 1.0)

    def test_normal_speed_conflicts_with_fast_speed_request(self):
        result = parse_prompt("Normale Geschwindigkeit und 2x schneller")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_faster_and_slower_requests_conflict(self):
        result = parse_prompt("Video schneller und danach langsamer machen")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_conflicting_speed_requests_are_rejected(self):
        result = parse_prompt("Video auf 2x und danach auf 0,5x Geschwindigkeit")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )

    def test_repeated_identical_speed_requests_are_accepted(self):
        result = parse_prompt("Video auf 2x und mit 2x Geschwindigkeit")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["speed"], 2.0)

    def test_real_body_modification_remains_unsupported(self):
        result = parse_prompt("Widebody und Spoiler hinzufügen")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Fahrzeugkarosserie per KI verändern", result["unsupported"])

    def test_music_generation_is_reported_as_unsupported(self):
        result = parse_prompt("Füge passende Hintergrundmusik hinzu")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Musik generieren oder hinzufügen", result["unsupported"])

    def test_background_music_does_not_trigger_background_removal(self):
        result = parse_prompt("Füge passende Hintergrundmusik hinzu")
        self.assertIn("Musik generieren oder hinzufügen", result["unsupported"])
        self.assertNotIn("Hintergrund entfernen oder ersetzen", result["unsupported"])

    def test_explicit_background_replacement_is_still_reported(self):
        result = parse_prompt("Ersetze den Hintergrund")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Hintergrund entfernen oder ersetzen", result["unsupported"])

    def test_voiceover_is_reported_as_unsupported(self):
        result = parse_prompt("Erstelle ein deutsches Voice-over")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("KI-Sprachaufnahme und Voice-over", result["unsupported"])

    def test_automatic_subtitles_are_reported_as_unsupported(self):
        result = parse_prompt("Automatische Untertitel hinzufügen")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Automatische Untertitel", result["unsupported"])

    def test_subtitle_translation_is_reported_as_unsupported(self):
        result = parse_prompt("Übersetze die Untertitel ins Englische")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Untertitel- und Videoübersetzung", result["unsupported"])

    def test_ai_video_extension_is_reported_as_unsupported(self):
        result = parse_prompt("Video um 10 Sekunden verlängern")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Video per KI verlängern", result["unsupported"])

    def test_content_analysis_is_reported_as_unsupported(self):
        result = parse_prompt("Analysiere TikTok Trends")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("TikTok- und Content-Analyse", result["unsupported"])


    def test_music_request_with_verb_first_is_reported(self):
        result = parse_prompt("Erstelle passende Hintergrundmusik")
        self.assertIn("Musik generieren oder hinzufügen", result["unsupported"])

    def test_sound_effect_request_with_verb_first_is_reported(self):
        result = parse_prompt("Füge passende Motorgeräusche hinzu")
        self.assertIn(
            "Soundeffekte generieren oder hinzufügen",
            result["unsupported"],
        )

    def test_subtitle_request_with_verb_first_is_reported(self):
        result = parse_prompt("Erstelle automatisch Untertitel")
        self.assertIn("Automatische Untertitel", result["unsupported"])

    def test_subtitle_request_using_add_subtitles_is_reported(self):
        result = parse_prompt("Füge englische Untertitel hinzu")
        self.assertIn("Automatische Untertitel", result["unsupported"])

    def test_video_extension_with_verb_first_is_reported(self):
        result = parse_prompt("Verlängere das Video um 5 Sekunden")
        self.assertIn("Video per KI verlängern", result["unsupported"])

    def test_tiktok_analysis_with_verb_first_is_reported(self):
        result = parse_prompt("Analysiere aktuelle TikTok Trends")
        self.assertIn("TikTok- und Content-Analyse", result["unsupported"])


    def test_cinematic_look_adds_subtle_vignette(self):
        result = parse_prompt("Cinematic look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("eq=contrast=1.15:saturation=1.12", result["video_filters"])
        self.assertIn("vignette", result["video_filters"])
        self.assertIn("Cinematic-Vignette", result["recognized"])

    def test_bmw_model_cinematic_edit_uses_safe_local_grading(self):
        result = parse_prompt("BMW M4 GTS cinematic edit")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])
        self.assertIn("Sportlicher Fahrzeug-Kontrast", result["recognized"])

    def test_luxury_car_edit_uses_safe_local_grading(self):
        result = parse_prompt("Luxury car edit")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])


    def test_video_stabilization_is_explicitly_reported(self):
        result = parse_prompt("Bitte Video stabilisieren")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("KI-Videostabilisierung", result["unsupported"])

    def test_ai_upscaling_is_explicitly_reported(self):
        result = parse_prompt("Skaliere das Video auf 4K hoch")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("KI-Auflösungsverbesserung", result["unsupported"])

    def test_object_tracking_is_explicitly_reported(self):
        result = parse_prompt("Verfolge das Auto im Video")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Objekt- und Personen-Tracking", result["unsupported"])

    def test_ai_slow_motion_interpolation_is_explicitly_reported(self):
        result = parse_prompt("Erzeuge flüssige Slow Motion mit Zwischenbildern")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["speed"], 0.8)
        self.assertIn(
            "KI-Zwischenbildberechnung für Zeitlupe",
            result["unsupported"],
        )


    def test_no_crop_prompt_selects_fit_mode(self):
        for prompt in (
            "Bitte das ganze Video vollständig sichtbar einpassen",
            "Video ohne cropping exportieren",
            "Nicht abschneiden und mit schwarzen Balken einpassen",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["fit_mode"], "fit")
                self.assertIn(
                    "Video vollständig einpassen (ohne Beschnitt)",
                    result["recognized"],
                )
    def test_conflicting_frame_rates_are_rejected(self):
        result = parse_prompt("Exportiere mit 24 FPS und danach mit 60 FPS")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Mehrere unterschiedliche Bildraten im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )
    def test_repeated_identical_frame_rates_are_accepted(self):
        result = parse_prompt("Exportiere mit 30 FPS und 30 FPS")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["fps"], 30)

    def test_unsupported_frame_rate_is_rejected(self):
        result = parse_prompt("Exportiere mit 48 FPS")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Bildrate wird nur mit 24, 30 oder 60 FPS unterstützt",
            result["unsupported"],
        )

    def test_conflicting_fit_and_crop_requests_are_reported(self):
        result = parse_prompt("Video nicht abschneiden, aber auf das Format zuschneiden")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Widersprüchliche Anweisungen: Video gleichzeitig vollständig einpassen und zuschneiden",
            result["unsupported"],
        )

    def test_explicit_crop_request_keeps_crop_mode(self):
        result = parse_prompt("Video auf das Format zuschneiden")
        self.assertEqual(result["fit_mode"], "crop")
        self.assertEqual(result["status"], "ready")

    def test_default_framing_keeps_existing_crop_behavior(self):
        result = parse_prompt("Bitte im Hochformat 9:16 exportieren")
        self.assertEqual(result["fit_mode"], "crop")


    def test_letterbox_color_prompts_select_safe_presets(self):
        cases = (
            ("Vollständig einpassen mit weißen Balken", "white"),
            ("Vollständig einpassen mit grauen Balken", "gray"),
            ("Vollständig einpassen mit schwarzen Balken", "black"),
            ("Fit video with white bars", "white"),
        )
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["fit_mode"], "fit")
                self.assertEqual(result["pad_color"], expected)

    def test_conflicting_letterbox_colors_are_rejected(self):
        result = parse_prompt(
            "Video vollständig einpassen mit weißen und schwarzen Balken"
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "Widersprüchliche Farben für die Einpassungsbalken",
            result["unsupported"],
        )

    def test_repeated_same_letterbox_color_is_accepted(self):
        result = parse_prompt(
            "Mit weißen Balken einpassen und weiße Balken verwenden"
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["pad_color"], "white")

    def test_letterbox_color_alone_enables_fit_mode(self):
        result = parse_prompt("Bitte mit weißen Balken exportieren")
        self.assertEqual(result["fit_mode"], "fit")
        self.assertEqual(result["pad_color"], "white")


    def test_instagram_feed_prompt_selects_four_by_five(self):
        for prompt in (
            "Bitte im 4:5 Format exportieren",
            "Instagram Feed Format",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), (1080, 1350))
                self.assertIn("Instagram-Feed 4:5", result["recognized"])

    def test_classic_landscape_prompt_selects_four_by_three(self):
        result = parse_prompt("Bitte im klassischen Querformat 4:3 exportieren")
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (1440, 1080))
        self.assertIn("Querformat 4:3", result["recognized"])


    def test_portrait_feed_prompt_selects_three_by_four(self):
        for prompt in (
            "Bitte im 3:4 Format exportieren",
            "Portrait Feed Format",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), (1080, 1440))
                self.assertIn("Hochformat 3:4", result["recognized"])


    def test_720p_scales_selected_aspect_ratio_proportionally(self):
        cases = (
            ("Querformat 16:9 in 720p", (1280, 720)),
            ("Hochformat 9:16 in 720p", (720, 1280)),
            ("Instagram Feed 4:5 in 720p", (720, 900)),
            ("klassisches Querformat 4:3 in 720p", (960, 720)),
        )
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), expected)
                self.assertIn("720p-Ausgabe", result["recognized"])

    def test_full_hd_keeps_full_resolution(self):
        result = parse_prompt("Querformat 16:9 in 1080p Full HD")
        self.assertEqual((result["width"], result["height"]), (1920, 1080))
        self.assertIn("1080p-Ausgabe", result["recognized"])


    def test_additional_photo_aspect_ratios(self):
        cases = (
            ("Bitte im 3:2 Format exportieren", (1620, 1080), "Querformat 3:2"),
            ("Bitte im 2:3 Format exportieren", (1080, 1620), "Hochformat 2:3"),
            ("Bitte im 2:3 Format in 720p exportieren", (720, 1080), "Hochformat 2:3"),
        )
        for prompt, expected_size, expected_label in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual((result["width"], result["height"]), expected_size)
                self.assertIn(expected_label, result["recognized"])


    def test_negated_brightness_direction_does_not_apply_filter(self):
        for prompt in ("Nicht heller machen", "Don't make it brighter", "Nicht abdunkeln", "Do not make it darker"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertFalse(any(item.startswith("eq=brightness=") for item in result["video_filters"]))

    def test_negated_brightness_with_opposite_direction_applies_only_positive(self):
        result = parse_prompt("Nicht heller, sondern dunkler")
        self.assertIn("eq=brightness=-0.08", result["video_filters"])
        self.assertNotIn("eq=brightness=0.08", result["video_filters"])

    def test_negated_grayscale_does_not_apply_monochrome_filter(self):
        for prompt in ("Kein Schwarz-Weiß", "Nicht monochrom", "No grayscale", "Without black and white"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("hue=s=0", result["video_filters"])

    def test_conflicting_brightness_directions_are_rejected(self):
        result = parse_prompt("Video heller und danach dunkler machen")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Widersprüchliche Anweisungen zur Helligkeit", result["unsupported"])
        self.assertFalse(any("brightness=" in item for item in result["video_filters"]))

    def test_conflicting_contrast_directions_are_rejected(self):
        result = parse_prompt("Mehr Kontrast und danach weniger Kontrast")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Widersprüchliche Anweisungen zum Kontrast", result["unsupported"])
        self.assertFalse(any("contrast=" in item for item in result["video_filters"]))

    def test_conflicting_saturation_directions_are_rejected(self):
        result = parse_prompt("Mehr Sättigung und danach weniger Sättigung")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Widersprüchliche Anweisungen zur Farbsättigung", result["unsupported"])
        self.assertFalse(any("saturation=" in item for item in result["video_filters"]))

    def test_single_image_correction_directions_remain_supported(self):
        cases = (
            ("Video heller machen", "eq=brightness=0.08"),
            ("Video dunkler machen", "eq=brightness=-0.08"),
            ("Mehr Kontrast", "eq=contrast=1.20"),
            ("Weniger Kontrast", "eq=contrast=0.85"),
            ("Mehr Sättigung", "eq=saturation=1.25"),
            ("Weniger Sättigung", "eq=saturation=0.75"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])
                if expected_filter == "vflip":
                    self.assertNotIn("hflip", result["video_filters"])



    def test_conflicting_audio_fade_directions_are_reported(self):
        result = parse_prompt("Ton einblenden und Ton ausblenden")
        self.assertIn("Widersprüchliche Ein- und Ausblendung des Tons", result["unsupported"])
        self.assertFalse(any("afade=" in item or "AUDIO_FADE_OUT" in item for item in result["audio_filters"]))

    def test_conflicting_video_fade_directions_are_reported(self):
        result = parse_prompt("Video Fade-in und Video Fade-out")
        self.assertIn("Widersprüchliche Ein- und Ausblendung des Videos", result["unsupported"])
        self.assertFalse(any("fade=" in item or "VIDEO_FADE_OUT" in item for item in result["video_filters"]))

    def test_audio_and_video_fades_can_be_combined_independently(self):
        result = parse_prompt("Ton einblenden und Video Fade-out")
        self.assertIn("AUDIO_FADE_IN_1S", result["audio_filters"])
        self.assertIn("VIDEO_FADE_OUT_1S", result["video_filters"])
        self.assertEqual(result["status"], "ready")



    def test_alternative_lowering_phrases_for_image_corrections(self):
        cases = (
            ("Helligkeit reduzieren", "eq=brightness=-0.08"),
            ("Kontrast verringern", "eq=contrast=0.85"),
            ("Bitte entsättige das Video", "eq=saturation=0.75"),
            ("Desaturate the footage", "eq=saturation=0.75"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])



    def test_mirror_commands_accept_verb_first_wording(self):
        cases = (
            ("Spiegle das Video horizontal", "hflip"),
            ("Spiegele das Video horizontal", "hflip"),
            ("Flip the video horizontally", "hflip"),
            ("Spiegle das Video vertikal", "vflip"),
            ("Spiegele das Video vertikal", "vflip"),
            ("Mirror the video vertically", "vflip"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])



    def test_sharpen_and_blur_requests_conflict(self):
        result = parse_prompt("Bitte Video schärfen und weichzeichnen")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Schärfen und Weichzeichnen widersprechen sich", result["unsupported"])
        self.assertNotIn("unsharp=5:5:0.8:3:3:0", result["video_filters"])
        self.assertNotIn("gblur=sigma=2", result["video_filters"])

    def test_sharpen_only_remains_supported(self):
        result = parse_prompt("Bitte Video schärfen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("unsharp=5:5:0.8:3:3:0", result["video_filters"])

    def test_blur_only_remains_supported(self):
        result = parse_prompt("Bitte Video weichzeichnen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("gblur=sigma=2", result["video_filters"])



    def test_grayscale_and_saturation_requests_conflict(self):
        for prompt in (
            "Schwarz-Weiß und mehr Farbsättigung",
            "Grayscale with less saturation",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertIn("Schwarz-Weiß und Farbsättigung widersprechen sich", result["unsupported"])
                self.assertIn("hue=s=0", result["video_filters"])
                self.assertNotIn("eq=saturation=1.25", result["video_filters"])
                self.assertNotIn("eq=saturation=0.75", result["video_filters"])

    def test_grayscale_without_saturation_remains_supported(self):
        result = parse_prompt("Bitte in Schwarz-Weiß umwandeln")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hue=s=0", result["video_filters"])



    def test_alternative_contrast_and_saturation_wording(self):
        cases = (
            ("Kontrast runterdrehen", "eq=contrast=0.85"),
            ("Kontrast hochdrehen", "eq=contrast=1.20"),
            ("Bitte Farbe rausnehmen", "eq=saturation=0.75"),
            ("Saturation down", "eq=saturation=0.75"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])



    def test_natural_brightness_verbs_are_supported(self):
        cases = (
            ("Video aufhellen", "eq=brightness=0.08"),
            ("Bitte die Aufnahme abdunkeln", "eq=brightness=-0.08"),
            ("Make the footage brighter", "eq=brightness=0.08"),
            ("Dim the video", "eq=brightness=-0.08"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])

    def test_opposing_natural_brightness_verbs_conflict(self):
        result = parse_prompt("Video aufhellen und anschließend abdunkeln")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Widersprüchliche Anweisungen zur Helligkeit", result["unsupported"])
        self.assertNotIn("eq=brightness=0.08", result["video_filters"])
        self.assertNotIn("eq=brightness=-0.08", result["video_filters"])



    def test_sepia_retro_look_adds_subtle_vignette(self):
        result = parse_prompt("Bitte Sepia Retro-Look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sepia-Retro-Look", result["recognized"])
        self.assertIn("colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131", result["video_filters"])
        self.assertIn("vignette", result["video_filters"])
        self.assertIn("Sepia-Retro-Vignette", result["recognized"])

    def test_plain_sepia_does_not_add_unrequested_vignette(self):
        result = parse_prompt("Bitte Sepia")
        self.assertEqual(result["status"], "ready")
        self.assertTrue(any(f.startswith("colorchannelmixer=") for f in result["video_filters"]))
        self.assertNotIn("vignette", result["video_filters"])

    def test_film_noir_preset_applies_monochrome_contrast_and_vignette(self):
        result = parse_prompt("Film Noir Look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hue=s=0", result["video_filters"])
        self.assertIn("eq=contrast=1.20", result["video_filters"])
        self.assertIn("vignette", result["video_filters"])
        self.assertIn("Film-Noir-Schwarz-Weiß", result["recognized"])

    def test_film_noir_conflicts_with_explicit_other_color_grade(self):
        result = parse_prompt("Film Noir und Sepia")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Film-Noir-Look widerspricht einem anderen Farblook oder ausdrücklich reduziertem Kontrast", result["unsupported"])
        self.assertNotIn("hue=s=0", result["video_filters"])
        self.assertFalse(any(f.startswith("colorchannelmixer=") for f in result["video_filters"]))
        self.assertNotIn("Sepia-Retro-Look", result["recognized"])

    def test_film_noir_conflicts_with_all_explicit_color_grades_but_preserves_unrelated_edits(self):
        cases = (
            ("Film Noir und wärmer", "colorbalance=rs=0.08"),
            ("Noir-Look und kühler Farbton", "colorbalance=rs=-0.06"),
        )
        for prompt, conflicting_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt + " und heller")
                self.assertEqual(result["status"], "partial")
                self.assertIn(
                    "Film-Noir-Look widerspricht einem anderen Farblook oder ausdrücklich reduziertem Kontrast",
                    result["unsupported"],
                )
                self.assertFalse(any(conflicting_filter in item for item in result["video_filters"]))
                self.assertNotIn("Film-Noir-Schwarz-Weiß", result["recognized"])
                self.assertIn("eq=brightness=0.08", result["video_filters"])
                self.assertIn("Heller", result["recognized"])

    def test_film_noir_conflicts_with_explicitly_lowered_contrast_but_keeps_other_edits(self):
        result = parse_prompt("Film Noir, weniger Kontrast und heller")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Film-Noir-Look widerspricht einem anderen Farblook oder ausdrücklich reduziertem Kontrast",
            result["unsupported"],
        )
        self.assertNotIn("eq=contrast=1.20", result["video_filters"])
        self.assertIn("eq=contrast=0.85", result["video_filters"])
        self.assertIn("eq=brightness=0.08", result["video_filters"])
        self.assertNotIn("Film-Noir-Kontrast", result["recognized"])

    def test_film_noir_and_explicit_monochrome_are_redundant_not_conflicting(self):
        result = parse_prompt("Film Noir und Schwarz-Weiß")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hue=s=0", result["video_filters"])
        self.assertIn("eq=contrast=1.20", result["video_filters"])
        self.assertIn("Film-Noir-Schwarz-Weiß", result["recognized"])
        self.assertFalse(result["unsupported"])

    def test_conflicting_color_looks_are_not_stacked(self):
        cases = (
            ("Schwarz-Weiß und Sepia", ("hue=s=0", "colorchannelmixer=")),
            ("Wärmer und Sepia", ("colorbalance=rs=0.08", "colorchannelmixer=")),
            ("Kühler Look und Schwarz-Weiß", ("colorbalance=rs=-0.06", "hue=s=0")),
            ("Wärmer und kühler Farbton", ("colorbalance=rs=0.08", "colorbalance=rs=-0.06")),
        )
        for prompt, forbidden in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertIn("Mehrere unterschiedliche Farblooks", " ".join(result["unsupported"]))
                for fragment in forbidden:
                    self.assertFalse(any(fragment in f for f in result["video_filters"]))

    def test_single_color_looks_remain_supported(self):
        cases = (
            ("Schwarz-Weiß", "hue=s=0"),
            ("Sepia", "colorchannelmixer="),
            ("Wärmer", "colorbalance=rs=0.08"),
            ("Kühler Farbton", "colorbalance=rs=-0.06"),
        )
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertTrue(any(expected in f for f in result["video_filters"]))



    def test_adjectival_warm_color_look_is_supported(self):
        for prompt in ("Warmer Farbton", "Warmer Look"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertTrue(any("colorbalance=rs=0.08" in f for f in result["video_filters"]))


    def test_last_seconds_cut_accepts_german_decimal_comma(self):
        result = parse_prompt("Die letzten 12,5 Sekunden behalten")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_last_seconds"], 12.5)
        self.assertEqual(result["trim_start_seconds"], 0.0)
        self.assertIsNone(result["trim_end_seconds"])

    def test_conflicting_last_seconds_and_explicit_range_are_rejected(self):
        result = parse_prompt("Die letzten 10 Sekunden behalten und von 5 bis 15 Sekunden schneiden")
        # The parser recognizes the conflict, but intentionally applies no trim.
        # "partial" is the public status because a conflict explanation is recognized.
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche Schnittbereiche im selben Auftrag sind widersprüchlich",
            result["unsupported"],
        )
        self.assertEqual(result["trim_start_seconds"], 0.0)
        self.assertIsNone(result["trim_end_seconds"])
        self.assertIsNone(result["trim_last_seconds"])

    def test_repeated_identical_last_seconds_cut_is_not_a_conflict(self):
        result = parse_prompt("Die letzten 10 Sekunden behalten, also last 10 seconds")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["trim_last_seconds"], 10.0)

    def test_trim_bounds_matrix_of_ten_boundary_cases(self):
        # Batch regression matrix: valid inclusive limits and invalid zero,
        # reversed, and over-limit requests must never produce a trim silently.
        cases = (
            ("von 0 bis 10 Sekunden schneiden", "ready", 0.0, 10.0, None),
            ("von 10 bis 10 Sekunden schneiden", "unsupported", 0.0, None, None),
            ("von 11 bis 10 Sekunden schneiden", "unsupported", 0.0, None, None),
            ("von 0 bis 601 Sekunden schneiden", "unsupported", 0.0, None, None),
            ("von 601 bis 602 Sekunden schneiden", "unsupported", 0.0, None, None),
            ("erste 0 Sekunden behalten", "unsupported", 0.0, None, None),
            ("erste 600 Sekunden behalten", "ready", 0.0, 600.0, None),
            ("erste 601 Sekunden behalten", "unsupported", 0.0, None, None),
            ("letzten 0 Sekunden behalten", "unsupported", 0.0, None, None),
            ("letzten 601 Sekunden behalten", "unsupported", 0.0, None, None),
        )
        for prompt, status, start, end, last in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["trim_start_seconds"], start)
                self.assertEqual(result["trim_end_seconds"], end)
                self.assertEqual(result["trim_last_seconds"], last)

    def test_conflicting_speed_requests_never_apply_arbitrary_speed_ten_cases(self):
        cases = (
            ("2x und 3x", 1.0),
            ("2x und normale Geschwindigkeit", 1.0),
            ("1,5x und 0,5x", 1.0),
            ("Geschwindigkeit auf 2 und Tempo auf 3", 1.0),
            ("schneller und langsamer", 1.0),
            ("faster and slower", 1.0),
            ("2x und schneller", 1.0),
            ("0,5-fach und 4-fach", 1.0),
            ("original speed und 2x", 1.0),
            ("Zeitlupe und 1,5x", 1.0),
        )
        for prompt, expected_speed in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertIn(
                    "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich",
                    result["unsupported"],
                )
                self.assertEqual(result["speed"], expected_speed)

    def test_speed_bounds_and_duplicate_values_ten_case_matrix(self):
        valid_cases = (
            ("0,1x", 0.1),
            ("0.5x", 0.5),
            ("1x", 1.0),
            ("1,25x", 1.25),
            ("2x", 2.0),
            ("4x", 4.0),
            ("2x und mit 2x Geschwindigkeit", 2.0),
        )
        invalid_cases = ("0x", "0,09x", "4,1x")
        for prompt, expected in valid_cases:
            with self.subTest(valid_prompt=prompt):
                result = parse_prompt("Geschwindigkeit " + prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["speed"], expected)
        for prompt in invalid_cases:
            with self.subTest(invalid_prompt=prompt):
                result = parse_prompt("Geschwindigkeit " + prompt)
                self.assertIn(
                    "Geschwindigkeit muss zwischen 0,1 und 4,0 liegen",
                    result["unsupported"],
                )
                self.assertEqual(result["speed"], 1.0)

    def test_fps_parser_supported_forms_and_conflicts(self):
        cases = (
            ("24fps", "ready", 24),
            ("30 fps", "ready", 30),
            ("60 frames per second", "ready", 60),
            ("24 bilder pro sekunde", "ready", 24),
            ("30 bilder/s", "ready", 30),
            ("fps auf 24", "ready", 24),
            ("fps auf 60", "ready", 60),
            ("25fps", "unsupported", 30),
            ("120 fps", "unsupported", 30),
            ("24fps und 60fps", "unsupported", 30),
            ("30fps und fps auf 30", "ready", 30),
        )
        for prompt, expected_status, expected_fps in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt("Video bearbeiten " + prompt)
                self.assertEqual(result["status"], expected_status)
                self.assertEqual(result["fps"], expected_fps)
                if expected_status == "unsupported" and prompt not in ("24fps und 60fps",):
                    self.assertIn(
                        "Bildrate wird nur mit 24, 30 oder 60 FPS unterstützt",
                        result["unsupported"],
                    )
                if prompt == "24fps und 60fps":
                    self.assertIn(
                        "Mehrere unterschiedliche Bildraten im selben Auftrag sind widersprüchlich",
                        result["unsupported"],
                    )


    def test_numeric_brightness_percent_is_bounded_and_parsed(self):
        cases = (("Helligkeit +20%", "eq=brightness=0.20"),
                 ("brightness -15%", "eq=brightness=-0.15"),
                 ("Helligkeit 0%", "eq=brightness=0.00"))
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])
                self.assertFalse(result["unsupported"])

    def test_zero_brightness_conflicts_with_directional_change(self):
        result = parse_prompt("Helligkeit 0% und heller")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Numerischer Helligkeitswert widerspricht der Richtungsanweisung",
            result["unsupported"],
        )
        self.assertFalse(any(f.startswith("eq=brightness=") for f in result["video_filters"]))

    def test_repeated_identical_numeric_brightness_is_deduplicated(self):
        result = parse_prompt("Helligkeit +10% und brightness +10%")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("eq=brightness=0.10"), 1)
        self.assertFalse(result["unsupported"])

    def test_numeric_brightness_outside_safe_range_is_rejected(self):
        for prompt in ("Helligkeit +80%", "brightness -99%"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertIn(
                    "Numerische Helligkeit muss zwischen -50 und +50 Prozent liegen",
                    result["unsupported"],
                )

    def test_conflicting_numeric_brightness_values_are_rejected(self):
        result = parse_prompt("Helligkeit +10% und brightness -20%")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche numerische Helligkeitswerte sind widersprüchlich",
            result["unsupported"],
        )


    def test_numeric_saturation_percent_is_bounded_and_parsed(self):
        cases = (
            ("Sättigung +20%", "eq=saturation=1.20"),
            ("Farbsättigung -25%", "eq=saturation=0.75"),
            ("saturation 0%", "eq=saturation=1.00"),
            ("Sättigung -100%", "eq=saturation=0.00"),
            ("saturation +200%", "eq=saturation=3.00"),
            ("saturation -100%", "eq=saturation=0.00"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])
                self.assertFalse(result["unsupported"])

    def test_repeated_identical_numeric_saturation_is_deduplicated(self):
        result = parse_prompt("Sättigung +20% und saturation +20%")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(
            result["video_filters"].count("eq=saturation=1.20"),
            1,
        )
        self.assertFalse(result["unsupported"])

    def test_zero_saturation_conflicts_with_directional_change(self):
        result = parse_prompt("Sättigung 0% und mehr Sättigung")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Numerischer Sättigungswert widerspricht der Richtungsanweisung",
            result["unsupported"],
        )
        self.assertFalse(any(f.startswith("eq=saturation=") for f in result["video_filters"]))

    def test_repeated_identical_numeric_saturation_deduplicates_german_and_english(self):
        result = parse_prompt("Farbsättigung +15% und saturation +15%")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("eq=saturation=1.15"), 1)
        self.assertFalse(result["unsupported"])

    def test_numeric_saturation_conflicting_direction_is_partial(self):
        result = parse_prompt("saturation +20% and less saturation")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Numerischer Sättigungswert widerspricht der Richtungsanweisung",
            result["unsupported"],
        )

    def test_numeric_saturation_rejects_out_of_range_and_conflicts(self):
        for prompt in ("Sättigung +250%", "saturation 999999%"):
            with self.subTest(prompt=prompt):
                out_of_range = parse_prompt(prompt)
                self.assertEqual(out_of_range["status"], "unsupported")
                self.assertIn(
                    "Numerische Sättigung muss zwischen -100 und +200 Prozent liegen",
                    out_of_range["unsupported"],
                )
        conflict = parse_prompt("Sättigung +20% und Sättigung -30%")
        self.assertEqual(conflict["status"], "partial")
        self.assertIn(
            "Mehrere unterschiedliche numerische Sättigungswerte sind widersprüchlich",
            conflict["unsupported"],
        )

    def test_numeric_saturation_conflicts_with_grayscale(self):
        result = parse_prompt("Schwarz-Weiß und Sättigung +20%")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Schwarz-Weiß und Farbsättigung widersprechen sich", result["unsupported"])


    def test_numeric_contrast_percent_is_bounded_and_parsed(self):
        cases = (("Kontrast +20%", "eq=contrast=1.20"),
                 ("contrast -25%", "eq=contrast=0.75"),
                 ("Kontrast 0%", "eq=contrast=1.00"),
                 ("Kontrast -100%", "eq=contrast=0.00"))
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["video_filters"])
                self.assertFalse(result["unsupported"])

    def test_repeated_identical_numeric_contrast_is_deduplicated(self):
        result = parse_prompt("Kontrast +20% und contrast +20%")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["video_filters"].count("eq=contrast=1.20"), 1)
        self.assertFalse(result["unsupported"])

    def test_zero_contrast_conflicts_with_directional_change(self):
        result = parse_prompt("Kontrast 0% und mehr Kontrast")
        self.assertEqual(result["status"], "partial")
        self.assertIn(
            "Numerischer Kontrastwert widerspricht der Richtungsanweisung",
            result["unsupported"],
        )
        self.assertFalse(any(f.startswith("eq=contrast=") for f in result["video_filters"]))

    def test_numeric_contrast_rejects_out_of_range_and_conflicting_values(self):
        invalid = parse_prompt("Kontrast +250%")
        self.assertEqual(invalid["status"], "unsupported")
        self.assertIn("Numerischer Kontrast muss zwischen -100 und +200 Prozent liegen", invalid["unsupported"])
        conflict = parse_prompt("Kontrast +20% und contrast -30%")
        self.assertEqual(conflict["status"], "partial")
        self.assertIn("Mehrere unterschiedliche numerische Kontrastwerte sind widersprüchlich", conflict["unsupported"])

    def test_numeric_contrast_conflicts_with_directional_request(self):
        result = parse_prompt("Kontrast +20% und weniger Kontrast")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Numerischer Kontrastwert widerspricht der Richtungsanweisung", result["unsupported"])

    def test_numeric_sharpness_percent_is_bounded_and_parsed(self):
        for prompt, expected in (("Schärfe 40%", "unsharp=5:5:0.600:3:3:0"),
                                ("sharpness 100%", "unsharp=5:5:1.500:3:3:0"),
                                ("Schärfe 0%", "unsharp=5:5:0.000:3:3:0")):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected, result["video_filters"])

    def test_numeric_sharpness_rejects_out_of_range_and_conflicting_values(self):
        invalid = parse_prompt("Schärfe 120%")
        self.assertEqual(invalid["status"], "unsupported")
        self.assertIn("Numerische Schärfe muss zwischen 0 und 100 Prozent liegen", invalid["unsupported"])
        conflict = parse_prompt("Schärfe 30% und Schärfe 70%")
        self.assertEqual(conflict["status"], "partial")
        self.assertIn("Mehrere unterschiedliche Schärfewerte sind widersprüchlich", conflict["unsupported"])

    def test_numeric_sharpness_conflicts_with_blur(self):
        result = parse_prompt("Schärfe 50% und weichzeichnen")
        self.assertEqual(result["status"], "partial")
        self.assertIn("Numerische Schärfe und Weichzeichnen widersprechen sich", result["unsupported"])



    def test_compound_export_specs_keep_independent_settings(self):
        result = parse_prompt(
            "TikTok Hochformat 9:16 in 720p mit 30 fps, heller und schärfer exportieren"
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual((result["width"], result["height"]), (720, 1280))
        self.assertEqual(result["fps"], 30)
        self.assertIn("eq=brightness=0.08", result["video_filters"])
        self.assertTrue(any(f.startswith("unsharp=") for f in result["video_filters"]))
        self.assertFalse(result["unsupported"])



    def test_ambiguous_slower_multiplier_never_applies_speed_but_keeps_safe_edits(self):
        cases = (
            "2x langsamer und heller",
            "1,5x slower and brighten the video",
            "langsamer um 1,5x, bitte schärfer",
            "slower to 2x and black and white",
        )
        for prompt in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["speed"], 1.0)
                self.assertTrue(result["unsupported"])
                self.assertTrue(result["recognized"])
                self.assertFalse(any("setpts" in f for f in result["video_filters"]))
                self.assertFalse(result["audio_filters"])


    def test_alternate_ambiguous_slower_multipliers_are_rejected(self):
        for prompt in (
            "2× langsamer und heller",
            "1,5 fach slower and brighten",
            "langsamer um 2 fach, bitte schärfer",
            "slower by 1,5× and black and white",
            "2-fach langsamer und heller",
            "langsamer um 1,5-fach, bitte schärfer",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["speed"], 1.0)
                self.assertTrue(any("mehrdeutig" in item for item in result["unsupported"]))
                self.assertFalse(any("setpts" in item for item in result["video_filters"]))

    def test_zoom_multipliers_are_not_misread_as_playback_speed(self):
        for prompt in ("Zoom 2x", "2x zoom", "Bitte 1,5x zoomen", "zooming 3x", "2-fach Zoom", "Zoom 2-fach"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["speed"], 1.0)
                self.assertFalse(any("Geschwindigkeit" in item or "-fache Geschwindigkeit" in item for item in result["recognized"]))


    def test_non_speed_multiplier_does_not_mask_explicit_playback_speed(self):
        cases = (
            ("2x lauter und 1,5x schneller", 1.5),
            ("3× größer, playback 2x", 2.0),
            ("2 fach höher und Geschwindigkeit auf 1,25", 1.25),
        )
        for prompt, expected_speed in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["speed"], expected_speed)
                self.assertEqual(result["status"], "partial")
                self.assertTrue(any(
                    "Multiplikatoren für Lautstärke" in item
                    for item in result["unsupported"]
                ))
                self.assertTrue(any("Geschwindigkeit" in item
                                    for item in result["recognized"]))

    def test_non_speed_multipliers_are_not_parsed_as_playback_speed(self):
        for prompt in ("2x lauter", "1,5x louder", "2x größer", "3x higher", "2x leiser", "2x smaller", "1,5x stärker", "2× lauter", "2 fach größer", "2fach größer", "2-fach größer", "2-fach lauter", "2-fach höher"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["speed"], 1.0)
                self.assertFalse(any(
                    "Geschwindigkeit" in item or "-fache Geschwindigkeit" in item
                    for item in result["recognized"]
                ))
                self.assertIn(result["status"], ("partial", "unsupported"))
                self.assertTrue(any("Multiplikatoren für Lautstärke" in item for item in result["unsupported"]))

    def test_fixed_telephone_band_effect_is_recognized_and_negation_is_respected(self):
        for prompt in (
            "Telefonfilter",
            "Telefon-Effekt",
            "Telefonstimme",
            "Klingt wie am Telefon",
            "telephone effect",
            "phone voice effect",
            "sound like a phone call",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("highpass=f=300", result["audio_filters"])
                self.assertIn("lowpass=f=3400", result["audio_filters"])
                self.assertFalse(result["unsupported"])

        for prompt in ("Kein Telefonfilter", "Ohne Telefon-Effekt", "No phone effect"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("highpass=f=300", result["audio_filters"])
                self.assertNotIn("lowpass=f=3400", result["audio_filters"])

    def test_fixed_voice_clarity_preset_adds_only_allowlisted_filters(self):
        for prompt in ("Stimme klarer", "Dialog verständlicher", "voice clarity", "make speech clearer"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("highpass=f=90", result["audio_filters"])
                self.assertIn("treble=g=2.5:f=3500:width_type=q:width=1", result["audio_filters"])
                self.assertFalse(result["unsupported"])

    def test_voice_clarity_negations_do_not_activate_the_preset(self):
        for prompt in (
            "Stimme nicht klarer machen",
            "Sprache nicht verständlicher",
            "Don't make the voice clearer",
            "Do not improve speech clarity",
            "Kein Voice Clarity Effekt",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("highpass=f=90", result["audio_filters"])
                self.assertNotIn(
                    "treble=g=2.5:f=3500:width_type=q:width=1",
                    result["audio_filters"],
                )

    def test_cinematic_letterbox_preset_adds_fixed_black_bars(self):
        result = parse_prompt("Cinematic black bars")
        self.assertEqual(result["status"], "ready")
        self.assertIn("drawbox=x=0:y=0:w=iw:h=ih*0.10:color=black:t=fill", result["video_filters"])
        self.assertIn("drawbox=x=0:y=ih*0.90:w=iw:h=ih*0.10:color=black:t=fill", result["video_filters"])
        self.assertFalse(result["unsupported"])

    def test_echo_removal_is_reported_as_unavailable(self):
        for prompt in ("Echo entfernen", "Remove echo", "Hall reduzieren"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("Echo- oder Hallentfernung", result["unsupported"])

    def test_echo_preset_accepts_action_before_effect(self):
        for prompt in ("Add echo", "Apply reverb", "Füge einen Hall hinzu", "Create echo"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("aecho=0.8:0.88:60:0.4", result["audio_filters"])

    def test_fixed_echo_preset_is_allowlisted_and_recognized(self):
        for prompt in (
            "Echo hinzufügen", "Hall hinzufügen", "subtle echo", "with echo",
            "leichter Hall", "dezenter Hall", "sanfter Echo",
            "subtle reverb", "light reverb", "mild reverb",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("aecho=0.8:0.88:60:0.4", result["audio_filters"])
                self.assertFalse(result["unsupported"])

    def test_fixed_noise_reduction_preset_is_allowlisted_and_recognized(self):
        for prompt in (
            "Hintergrundrauschen reduzieren",
            "Rauschen entfernen",
            "reduce background noise",
            "noise reduction",
            "Audio-Rauschen reduzieren",
            "denoise audio",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("afftdn=nf=-25:tn=1", result["audio_filters"])
                self.assertFalse(result["unsupported"])

    def test_negated_noise_reduction_never_adds_denoise_filter(self):
        for prompt in (
            "Rauschen nicht entfernen",
            "Hintergrundrauschen nicht reduzieren",
            "Don't reduce background noise",
            "Do not remove the noise",
            "No noise reduction",
            "Ohne Rauschunterdrückung",
            "Without noise reduction",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertNotIn("afftdn=nf=-25:tn=1", result["audio_filters"])
                self.assertIn(
                    "Rauschminderung ausdrücklich ausgeschlossen",
                    result["recognized"],
                )

    def test_positive_noise_reduction_still_works_after_negation_support(self):
        for prompt in (
            "Hintergrundrauschen reduzieren",
            "Rauschen entfernen",
            "Reduce background noise",
            "Audio noise reduction",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("afftdn=nf=-25:tn=1", result["audio_filters"])
                self.assertNotIn(
                    "Rauschminderung ausdrücklich ausgeschlossen",
                    result["recognized"],
                )

    def test_fixed_treble_presets_are_recognized_and_conflicts_rejected(self):
        boost = parse_prompt("Höhen verstärken")
        self.assertEqual(boost["status"], "ready")
        self.assertIn("treble=g=3:f=4000:width_type=q:width=1", boost["audio_filters"])
        reduce = parse_prompt("weniger Höhen")
        self.assertEqual(reduce["status"], "ready")
        self.assertIn("treble=g=-3:f=4000:width_type=q:width=1", reduce["audio_filters"])
        conflict = parse_prompt("Treble boost und Höhen reduzieren")
        self.assertEqual(conflict["status"], "partial")
        self.assertIn("Widersprüchliche Höhen-Anweisungen", conflict["unsupported"])
        self.assertFalse(any(item.startswith("treble=") for item in conflict["audio_filters"]))

    def test_fixed_bass_presets_are_recognized_and_conflicts_rejected(self):
        boost = parse_prompt("Bass verstärken")
        self.assertEqual(boost["status"], "ready")
        self.assertIn("bass=g=4.5:f=100:width_type=q:width=1", boost["audio_filters"])
        reduce = parse_prompt("weniger Bass")
        self.assertEqual(reduce["status"], "ready")
        self.assertIn("bass=g=-4:f=100:width_type=q:width=1", reduce["audio_filters"])
        conflict = parse_prompt("Bass boost und Bass reduzieren")
        self.assertEqual(conflict["status"], "partial")
        self.assertIn("Widersprüchliche Bass-Anweisungen", conflict["unsupported"])
        self.assertFalse(any(item.startswith("bass=") for item in conflict["audio_filters"]))

    def test_negated_bass_eq_requests_do_not_activate_filters(self):
        for prompt in (
            "Bass nicht verstärken",
            "Bass nicht reduzieren",
            "Don't boost the bass",
            "Do not reduce the bass",
            "No bass boost",
            "No bass reduction",
            "Keinen Bass-Boost",
            "Keine Bassabsenkung",
            "No bass increase",
            "No bass cut",
            "Ohne Bassanhebung",
            "Bass bitte unverändert lassen",
            "Do not change the bass",
            "Ohne Bassabsenkung",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertFalse(any(item.startswith("bass=") for item in result["audio_filters"]))

    def test_negated_treble_eq_requests_do_not_activate_filters(self):
        for prompt in (
            "Höhen nicht verstärken",
            "Höhen nicht reduzieren",
            "Don't boost the treble",
            "Do not reduce the highs",
            "No treble boost",
            "No highs reduction",
            "Keine Höhenanhebung",
            "Keine Höhenabsenkung",
            "No highs increase",
            "No treble cut",
            "Ohne Höhenanhebung",
            "Höhen bitte unverändert lassen",
            "Do not change the highs",
            "Ohne Höhenabsenkung",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertFalse(any(item.startswith("treble=") for item in result["audio_filters"]))

    def test_explicit_treble_request_overrides_voice_clarity_preset_boost(self):
        cases = (
            ("Stimme klarer und Höhen verstärken", "treble=g=3:f=4000:width_type=q:width=1"),
            ("Stimme klarer und Höhen reduzieren", "treble=g=-3:f=4000:width_type=q:width=1"),
        )
        clarity_boost = "treble=g=2.5:f=3500:width_type=q:width=1"
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn("highpass=f=90", result["audio_filters"])
                self.assertIn(expected_filter, result["audio_filters"])
                self.assertNotIn(clarity_boost, result["audio_filters"])
                self.assertIn(
                    "Explizite Höhenkorrektur ersetzt Höhenanhebung des Sprach-Presets",
                    result["recognized"],
                )

    def test_voice_clarity_keeps_its_default_presence_boost_without_explicit_treble_request(self):
        result = parse_prompt("Stimme klarer machen")
        self.assertIn("highpass=f=90", result["audio_filters"])
        self.assertIn(
            "treble=g=2.5:f=3500:width_type=q:width=1",
            result["audio_filters"],
        )
        self.assertFalse(any("ersetzt Höhenanhebung" in item for item in result["recognized"]))

    def test_negated_eq_direction_does_not_block_opposite_explicit_direction(self):
        cases = (
            ("Bass nicht verstärken, sondern reduzieren", "bass=g=-4:f=100:width_type=q:width=1"),
            ("Bass nicht reduzieren, sondern verstärken", "bass=g=4.5:f=100:width_type=q:width=1"),
            ("Höhen nicht verstärken, sondern reduzieren", "treble=g=-3:f=4000:width_type=q:width=1"),
            ("Höhen nicht reduzieren, sondern verstärken", "treble=g=3:f=4000:width_type=q:width=1"),
        )
        for prompt, expected_filter in cases:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertIn(expected_filter, result["audio_filters"])

    def test_mute_conflict_clears_audio_effect_filters_deterministically(self):
        result = parse_prompt("Ton entfernen und Bass verstärken")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertEqual(result["audio_filters"], [])
        self.assertIn(
            "Ton entfernen kann nicht gleichzeitig mit Audioeffekten oder Lautstärkeänderungen ausgeführt werden",
            result["unsupported"],
        )

    def test_mute_conflicts_with_implicit_percent_volume_setting(self):
        result = parse_prompt("Ton entfernen und auf 80 Prozent setzen")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertTrue(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_mute_does_not_conflict_with_explicit_brightness_percent_setting(self):
        result = parse_prompt("Ton entfernen und Helligkeit auf 80 Prozent setzen")
        self.assertTrue(result["remove_audio"])
        self.assertNotIn(
            "Ton entfernen kann nicht gleichzeitig mit Audioeffekten oder Lautstärkeänderungen ausgeführt werden",
            result["unsupported"],
        )

    def test_mute_does_not_conflict_with_unrelated_video_percentage(self):
        result = parse_prompt("Ton entfernen und Helligkeit auf 80 Prozent")
        self.assertTrue(result["remove_audio"])
        self.assertNotIn(
            "Ton entfernen kann nicht gleichzeitig mit Audioeffekten oder Lautstärkeänderungen ausgeführt werden",
            result["unsupported"],
        )

    def test_mute_conflict_with_relative_volume_does_not_leave_volume_filter(self):
        result = parse_prompt("Mute and volume up")
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["remove_audio"])
        self.assertEqual(result["audio_filters"], [])
        self.assertIn(
            "Ton entfernen kann nicht gleichzeitig mit Audioeffekten oder Lautstärkeänderungen ausgeführt werden",
            result["unsupported"],
        )

    def test_explicit_volume_with_negated_relative_direction_is_not_conflict(self):
        for prompt, expected in (
            ("Volume 80 percent, not louder", "volume=0.8"),
            ("Ton auf 80 Prozent, nicht leiser", "volume=0.8"),
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["audio_filters"], [expected])

    def test_mute_with_negated_relative_direction_is_not_conflict(self):
        for prompt in ("Mute, not louder", "Ton entfernen, nicht leiser"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertTrue(result["remove_audio"])
                self.assertEqual(result["audio_filters"], [])
                self.assertFalse(any("gleichzeitig" in item for item in result["unsupported"]))

    def test_negated_echo_requests_never_enable_echo_preset(self):
        for prompt in (
            "Kein Echo hinzufügen",
            "Hall nicht hinzufügen",
            "Do not add echo",
            "Don't apply reverb",
            "Without echo",
            "Add no reverb",
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("aecho=0.8:0.88:60:0.4", result["audio_filters"])


    def test_natural_dry_audio_requests_do_not_add_echo(self):
        for prompt in ("Avoid adding echo", "Please skip reverb", "Keep the audio dry", "Leave sound dry", "I do not want any echo added", "Never apply reverb", "Do not add any echo", "Please do not apply any reverb", "Do not use echo", "Never enable reverb", "Do not include echo", "No echo should be added", "Reverb must not be applied", "Do not put any echo on", "Never put reverb in", "No echo whatsoever", "No reverb at all"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("aecho=0.8:0.88:60:0.4", result["audio_filters"])


    def test_german_music_volume_commands_and_negations(self):
        for prompt in ("Mach die Musik lauter", "Drehe Musik hoch", "Mach die Musik auf", "Musik aufdrehen", "Musik hochdrehen", "Musik erhöhen", "Musik verstärken"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=1.5", result["audio_filters"])
        for prompt in ("Mach die Musik leiser", "Drehe Musik runter", "Musik runterdrehen", "Musik herunterdrehen", "Musik reduzieren", "Musik senken"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=0.7", result["audio_filters"])
        for prompt in ("Mach die Musik nicht lauter", "Mach Musik nicht hoch"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
        for prompt in ("Mach die Musik nicht leiser", "Mach Musik nicht runter"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=0.7", result["audio_filters"])

    def test_natural_german_volume_commands_and_negations(self):
        for prompt in ("Mach den Ton lauter", "Mache die Lautstärke hoch", "Lautstärke aufdrehen", "Audio hochregeln"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=1.5", result["audio_filters"])
        for prompt in ("Mach den Ton leiser", "Mache die Lautstärke runter", "Lautstärke runterdrehen", "Audio herunterdrehen"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=0.7", result["audio_filters"])
        for prompt in ("Mach den Ton nicht lauter", "Mache Audio nicht hoch"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
        for prompt in ("Mach den Ton nicht leiser", "Mache Audio nicht runter"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=0.7", result["audio_filters"])

    def test_conversational_german_turn_audio_commands_and_negations(self):
        for prompt in ("Dreh den Ton hoch", "Drehe Audio auf", "Dreht die Lautstärke hoch"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=1.5", result["audio_filters"])
        for prompt in ("Dreh den Ton runter", "Drehe Audio herunter", "Dreht die Lautstärke runter"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertIn("volume=0.7", result["audio_filters"])
        for prompt in ("Dreh den Ton nicht hoch", "Drehe Audio nicht auf"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=1.5", result["audio_filters"])
                self.assertNotIn("Ton lauter", result["recognized"])
        for prompt in ("Dreh den Ton nicht runter", "Drehe Audio nicht herunter"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertNotIn("volume=0.7", result["audio_filters"])
                self.assertNotIn("Ton leiser", result["recognized"])


    def test_explicit_music_and_audio_percentage_levels_and_validation(self):
        for prompt, expected in (
            ("Musik auf 80 Prozent", "volume=0.8"),
            ("Music to 125 percent", "volume=1.25"),
            ("Audio auf 0%", "volume=0"),
            ("Ton auf 100 Prozent", "volume=1"),
            ("Hintergrundmusik auf 70%", "volume=0.7"),
            ("Musiklautstärke auf 80%", "volume=0.8"),
            ("Music Volume to 120 percent", "volume=1.2"),
            ("Audio Volume auf 90%", "volume=0.9"),
        ):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["audio_filters"], [expected])

        for prompt in ("Musik auf 201 Prozent", "Audio auf 250 percent"):
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt)
                self.assertEqual(result["status"], "unsupported")
                self.assertTrue(any("0 und 200" in item or "zwischen 0 und 200" in item
                                   for item in result["unsupported"]))

        decimal = parse_prompt("Musiklautstärke auf 80,5 Prozent")
        self.assertEqual(decimal["status"], "unsupported")
        self.assertTrue(any("ganze Prozentzahl" in item for item in decimal["unsupported"]))

    def test_explicit_music_percentage_conflicts_with_mute_and_relative_volume(self):
        muted = parse_prompt("Ton entfernen und Musik auf 80 Prozent")
        self.assertEqual(muted["status"], "partial")
        self.assertEqual(muted["audio_filters"], [])
        self.assertTrue(any("gleichzeitig" in item for item in muted["unsupported"]))

        conflict = parse_prompt("Musik auf 80 Prozent und lauter")
        self.assertEqual(conflict["status"], "unsupported")
        self.assertTrue(any("relative Lautstärkeänderung" in item for item in conflict["unsupported"]))



    def test_multiple_crossfades_and_overlapping_scene_transitions_are_explicitly_unsupported(self):
        prompts = (
            "drei Crossfades zwischen überlappenden Szenen",
            "three xfade transitions across overlapping scenes",
            "multiple acrossfade transitions between scenes",
            "Schwarz-Weiß und mehrere Crossfades zwischen Szenen",
        )
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                result = parse_prompt(prompt if "Schwarz-Weiß" in prompt else "Schwarz-Weiß und " + prompt)
                self.assertEqual(result["status"], "partial")
                self.assertIn("Automatische Szenenübergänge", result["unsupported"])
                self.assertIn("hue=s=0", result["video_filters"])

if __name__ == "__main__":
    unittest.main()
