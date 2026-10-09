from abc import ABC, abstractmethod


class Regler(ABC):
    """Gemeinsame Schnittstelle für alle Steuerungen des Arms."""

    def zuruecksetzen(self):
        """Wird vor jeder Mission aufgerufen."""

    @abstractmethod
    def aktion(self, zustand, ziel):
        """Liefert (Motorbefehl, geträumte Handbahn oder None)."""
