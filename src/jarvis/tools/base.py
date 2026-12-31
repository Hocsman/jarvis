"""Base tool interface for Jarvis tools.

This module defines the common interface that all tools must implement,
ensuring consistency with MCP tool format and enabling dictionary-based execution.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable
from .types import ToolExecutionResult


class ToolContext:
    """Context object containing all the resources a tool might need."""

    def __init__(
        self,
        db,
        cfg,
        system_prompt: str,
        original_prompt: str,
        redacted_text: str,
        user_print: Callable[[str], None],
        language: Optional[str] = None,
        origin: Optional[str] = None,
        satellite: Optional[Any] = None,
    ):
        self.db = db
        self.cfg = cfg
        self.system_prompt = system_prompt
        self.original_prompt = original_prompt
        self.redacted_text = redacted_text
        self.user_print = user_print
        # ISO-639-1 code of the language Whisper auto-detected for the current
        # utterance (e.g. "en", "tr", "de"). None when the tool is invoked
        # outside the voice path (evals, unit tests, text entry) — tools must
        # treat absence as "no signal" and fall back to their own default
        # rather than assuming English.
        self.language = language
        # What set this turn going — "voix", "robot" (a satellite), "chat",
        # "routine". A tool that writes a row of its own stamps it with this,
        # so the user can later tell something they asked for from something
        # that happened while they were away.
        self.origin = origin
        # What the device he is speaking through does when told to
        # (`satellite/controls.py`). None everywhere else, and through a
        # device that offers nothing.
        self.satellite = satellite


class Tool(ABC):
    """Base class for all Jarvis tools.

    This interface matches the MCP tool format with name, description, and inputSchema
        properties, while providing a simple execution interface focused on tool logic.

        Implementation guideline:
        - Put all operational logic directly in the `run` method.
        - Keep helper functions module-level only when they provide clear reuse (e.g. the
            weather tool's place extractor, which tests patch). Otherwise inline.
        - `run` receives validated args (per schema) and a `ToolContext` giving access to db, cfg,
            prompts, redacted_text, language, origin, and a user_print callable.
    """

    # Whether running this writes Yuba's own state — the core files, the
    # reminders table.
    #
    # A second axis, not a louder risk. Three tools return ``lecture``
    # from ``risk_for`` and all justify it the same way: they write only
    # into files the user can reopen and correct by hand. That reasoning
    # is sound and depends entirely on someone being there. At 14:00 a
    # wrong entry is visible in the reply and correctable in the next
    # breath; at 07:00 nobody reopens anything, and an unattended write
    # to the core would put a sentence into every later prompt with no
    # turn in which it was ever seen.
    #
    # So the risk stays where it is — raising it would make her ask
    # permission to write down what she was just asked to write down —
    # and this carries what that justification assumes, for callers that
    # run without a user present.
    #
    # Defaults to False, the opposite of ``risk_for``'s default and right
    # for the opposite reason: over-claiming here would stop a routine
    # reading something harmless.
    writes_own_state: bool = False

    # Whether the tool blocks until a person does something.
    #
    # On macOS `screenshot` shells out to `screencapture -i`, which waits
    # for a rectangle to be dragged, with no timeout. At 07:00 nobody drags
    # anything, and `subprocess.run` waits forever — holding the routine
    # runner's single slot, which is what every other routine queues on.
    # One such tool in one envelope would stop the whole feature until a
    # restart, silently.
    #
    # A separate axis from the risk, like `writes_own_state`, and for the
    # same reason: it is not that the call is dangerous, it is that its
    # justification assumes somebody is there.
    needs_a_human: bool = False

    # Whether running this reads his own life rather than the world.
    #
    # A third axis for the same reason as the other two: the hazard is
    # not that the call is dangerous, it is that its justification
    # assumes somebody is there. Forming an opinion about him out of a
    # fortnight of his journal is only defensible because he is in the
    # room to hear it and say no.
    reads_his_life: bool = False

    # Whether the generated `outils.md` must leave this tool out, so each
    # call is judged at its own risk.
    #
    # The generator classifies a tool from its empty call, and one line in
    # the file then decides every call of it. That suits most tools, even
    # one whose calls range in risk: `localFiles` with no operation is
    # destructive, so it lands under `## Demande`, and a read that asks too
    # raises a card describing exactly the read that will run. It does not
    # suit two. `claudeCode` with no task only asks how a job is going, so
    # it would land under `## Libre`, and a line there frees every call of
    # it, a change to the user's code included. `stopClaudeCode`'s harmless
    # call is a misfiled instruction that stops nothing, and under
    # `## Demande` it would raise a card asking to approve a stop that will
    # not happen. Left out, each call falls back to the default for its own
    # risk.
    classified_per_call: bool = False

    # Whether the tool acts on the device he is speaking through.
    #
    # Such a tool exists only in a turn that comes from one: at the computer
    # it is not in the catalogue, since there it could only say that there is
    # no device. The device is handed to the call (`ToolContext.satellite`)
    # rather than looked up, because two of them can be connected at once.
    needs_satellite: bool = False

    # The tools whose results no longer hold once this one has run.
    #
    # Within a reply, a call already run is not run again: it is answered
    # from what it returned (`reply/reply.spec.md`, Duplicate suppression).
    # That holds as long as nothing has changed in between. Once the head has
    # turned, the same question asked of the camera is another photo.
    outdates: frozenset = frozenset()

    def offered(self, cfg) -> bool:
        """Whether the router and the model are shown this tool at all.

        False for a tool switched off in the settings, or with nothing to
        act on (`stopClaudeCode` while no job runs): shown, it would cost
        every routing call its description and could only refuse.
        Not a gate: a call that arrives anyway still runs the tool, which
        says why it cannot act.
        """
        return True

    @property
    @abstractmethod
    def name(self) -> str:
        """The canonical tool identifier (camelCase)."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what the tool does."""
        pass

    @property
    @abstractmethod
    def inputSchema(self) -> Dict[str, Any]:
        """JSON Schema for tool arguments (matches MCP format)."""
        pass

    def risk_for(self, args: Optional[Dict[str, Any]]) -> str:
        """What running this tool with these arguments does to the world.

        One of ``RISK_READ`` / ``RISK_ACTION`` / ``RISK_DESTRUCTIVE``
        (see ``tools/policy.py``). Takes the arguments because one tool
        can span the range: ``localFiles`` reads, writes and deletes
        under a single name, and a risk fixed at the class level would
        make reading a file need permission.

        The default is destructive, deliberately. A tool added later by
        someone who never read this docstring will ask before it acts
        instead of sliding through the gate unclassified.
        """
        from .policy import RISK_DESTRUCTIVE

        return RISK_DESTRUCTIVE

    def about_to(self, args: Optional[Dict[str, Any]]) -> Optional[str]:
        """What this call is about to do, for the question that asks before
        it: the French words that follow "je m'apprête à". None says the
        name of the tool instead (see ``describe_action``).

        The words are written here. The arguments may choose between them and
        are never put in them: they are the model's, and a sentence of hers
        says nothing it wrote.
        """
        return None

    @abstractmethod
    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        """Execute the tool with the given arguments and context.

        This is the only method tools need to implement. All common concerns
        like user printing, database access, config, etc. are provided via context.

        Args:
            args: Dictionary containing tool arguments (validated against inputSchema)
            context: ToolContext with db, cfg, user_print, etc.

        Returns:
            ToolExecutionResult with execution results
        """
        pass

    def execute(
        self,
        db,
        cfg,
        tool_args: Optional[Dict[str, Any]],
        system_prompt: str,
        original_prompt: str,
        redacted_text: str,
        user_print: Callable[[str], None],
        language: Optional[str] = None,
        origin: Optional[str] = None,
        satellite: Optional[Any] = None,
    ) -> ToolExecutionResult:
        """Execute the tool (internal method used by registry).

        This method creates the context and calls the tool's run method.
        Tools should implement run(), not this method.
        """
        context = ToolContext(
            db=db,
            cfg=cfg,
            system_prompt=system_prompt,
            original_prompt=original_prompt,
            redacted_text=redacted_text,
            user_print=user_print,
            language=language,
            origin=origin,
            satellite=satellite,
        )
        return self.run(tool_args, context)
