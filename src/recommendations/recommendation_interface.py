
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.8: INTERACTIVE RECOMMENDATION INTERFACE

Features:
1. Collect user preferences interactively.
2. Validate numerical inputs.
3. Generate hard constraints and soft preferences.
4. Call the integrated Module 6.7 recommendation engine.
5. Display personalized recommendations and explanations.
"""

from src.recommendations.recommendation_engine import (
    VehicleRecommendationEngine
)


class RecommendationInterface:

    def __init__(self):

        print("\n" + "=" * 75)
        print("WELCOME TO THE VEHICLE RECOMMENDATION SYSTEM")
        print("=" * 75)

        self.engine = VehicleRecommendationEngine()

    # --------------------------------------------------------
    # INPUT HELPERS
    # --------------------------------------------------------

    @staticmethod
    def get_numeric_input(prompt, minimum=None):

        while True:

            value = input(prompt).strip()

            if value == "":
                return None

            try:
                number = float(value)

                if minimum is not None and number < minimum:
                    print(f"Please enter a value of at least {minimum}.")
                    continue

                return number

            except ValueError:
                print("Invalid input. Please enter a numeric value.")

    @staticmethod
    def get_text_input(prompt):

        value = input(prompt).strip()

        if not value:
            return None

        return value.lower()

    # --------------------------------------------------------
    # COLLECT USER PREFERENCES
    # --------------------------------------------------------

    def collect_preferences(self):

        print("\n" + "=" * 75)
        print("STEP 1: ENTER YOUR VEHICLE REQUIREMENTS")
        print("=" * 75)

        print("\nEnter your requirements below.")
        print("Press ENTER to skip an optional preference.")

        hard_constraints = {}
        soft_preferences = {}

        # Budget
        print("\n--- BUDGET ---")

        budget_max = self.get_numeric_input(
            "Maximum budget: ",
            minimum=0
        )

        if budget_max is not None:
            hard_constraints["budget_max"] = budget_max

        budget_min = self.get_numeric_input(
            "Minimum budget (optional): ",
            minimum=0
        )

        if budget_min is not None:
            hard_constraints["budget_min"] = budget_min

        if (
            budget_min is not None
            and budget_max is not None
            and budget_min > budget_max
        ):
            print("Minimum budget cannot exceed maximum budget.")
            return None, None

        # Fuel type
        print("\n--- FUEL TYPE ---")
        print("Examples: gas, diesel")

        fuel_type = self.get_text_input(
            "Required fuel type (optional): "
        )

        if fuel_type:
            hard_constraints["fuel_type"] = fuel_type

        # Manufacturer
        print("\n--- MANUFACTURER ---")

        make = self.get_text_input(
            "Preferred manufacturer (optional): "
        )

        if make:
            soft_preferences["make"] = make

        # Body style
        print("\n--- BODY STYLE ---")
        print("Examples: sedan, hatchback, convertible, wagon")

        body_style = self.get_text_input(
            "Preferred body style (optional): "
        )

        if body_style:
            soft_preferences["body_style"] = body_style

        # Minimum mileage
        print("\n--- FUEL EFFICIENCY ---")

        average_mpg_min = self.get_numeric_input(
            "Minimum average MPG (optional): ",
            minimum=0
        )

        if average_mpg_min is not None:
            soft_preferences["average_mpg_min"] = average_mpg_min

        # Minimum horsepower
        print("\n--- ENGINE PERFORMANCE ---")

        horsepower_min = self.get_numeric_input(
            "Minimum horsepower (optional): ",
            minimum=0
        )

        if horsepower_min is not None:
            soft_preferences["horsepower_min"] = horsepower_min

        return hard_constraints, soft_preferences

    # --------------------------------------------------------
    # DISPLAY USER PREFERENCES
    # --------------------------------------------------------

    @staticmethod
    def display_preferences(hard_constraints, soft_preferences):

        print("\n" + "=" * 75)
        print("YOUR SELECTED PREFERENCES")
        print("=" * 75)

        print("\nHARD CONSTRAINTS:")

        if hard_constraints:
            for key, value in hard_constraints.items():
                print(f"  {key}: {value}")
        else:
            print("  No hard constraints selected.")

        print("\nSOFT PREFERENCES:")

        if soft_preferences:
            for key, value in soft_preferences.items():
                print(f"  {key}: {value}")
        else:
            print("  No soft preferences selected.")

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    def generate_results(
        self,
        hard_constraints,
        soft_preferences,
        top_n=10
    ):

        print("\n" + "=" * 75)
        print("GENERATING PERSONALIZED RECOMMENDATIONS")
        print("=" * 75)

        try:

            result = self.engine.generate_recommendations(
                hard_constraints=hard_constraints,
                soft_preferences=soft_preferences,
                user_id="INTERACTIVE_USER",
                top_n=top_n,
                content_weight=0.5,
                preference_weight=0.5,
                save_results=True,
                show_explanations=True
            )

            return result

        except (ValueError, KeyError) as error:

            print(f"\nInput or preference error: {error}")
            return None

        except Exception as error:

            print(f"\nRecommendation generation failed: {error}")
            raise

    # --------------------------------------------------------
    # MAIN INTERFACE
    # --------------------------------------------------------

    def run(self):

        while True:

            print("\n" + "=" * 75)
            print("VEHICLE RECOMMENDATION MENU")
            print("=" * 75)

            print("1. Find recommended vehicles")
            print("2. Exit")

            choice = input("\nSelect an option: ").strip()

            if choice == "1":

                hard_constraints, soft_preferences = (
                    self.collect_preferences()
                )

                if hard_constraints is None:
                    print("\nPlease enter valid preferences again.")
                    continue

                self.display_preferences(
                    hard_constraints,
                    soft_preferences
                )

                confirm = input(
                    "\nGenerate recommendations? (yes/no): "
                ).strip().lower()

                if confirm not in ("yes", "y"):
                    print("\nRecommendation cancelled.")
                    continue

                top_n = self.get_numeric_input(
                    "\nNumber of recommendations (default 10): ",
                    minimum=1
                )

                if top_n is None:
                    top_n = 10

                top_n = int(top_n)

                self.generate_results(
                    hard_constraints=hard_constraints,
                    soft_preferences=soft_preferences,
                    top_n=top_n
                )

                input("\nPress ENTER to return to the main menu...")

            elif choice == "2":

                print("\nThank you for using the Vehicle Recommendation System!")
                break

            else:

                print("\nInvalid option. Please select 1 or 2.")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    interface = RecommendationInterface()
    interface.run()


if __name__ == "__main__":
    main()
