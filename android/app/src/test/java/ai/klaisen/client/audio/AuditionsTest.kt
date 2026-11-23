package ai.klaisen.client.audio

import org.junit.Assert.assertEquals
import org.junit.Test

class AuditionsTest {
    @Test fun labelsAreReadable() {
        assertEquals("sparkly cheer coach · take 2", Auditions.label("sparkly_cheer_coach_take2.wav"))
        assertEquals("Current coach voice", Auditions.label("current_coach.wav"))
        assertEquals("plain name", Auditions.label("plain_name.wav"))
    }

    @Test fun currentFirstThenTheRankingThenTheRest() {
        val files = listOf("b_take1.wav", "current_coach.wav", "a_take2.wav", "z_take1.wav", "notes.txt", "a_take1.wav")
        val ranking = listOf("z_take1", "a_take2", "missing_take9")
        assertEquals(
            listOf("current_coach.wav", "z_take1.wav", "a_take2.wav", "a_take1.wav", "b_take1.wav"),
            Auditions.order(files, ranking),
        )
    }

    @Test fun rankingFileIsOneNamePerLineIgnoringCommentsAndBlanks() {
        assertEquals(
            listOf("sparkly_cheer_coach_take2", "young_radio_host_take3"),
            Auditions.parseRanking("# best first\nsparkly_cheer_coach_take2\n\n  young_radio_host_take3.wav  \n"),
        )
    }
}
